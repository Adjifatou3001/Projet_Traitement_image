import cv2
import numpy as np
import mediapipe as mp
from datetime import datetime

from db import init_db, load_users_and_embeddings, log_attendance
from vision import FaceEngine, cosine_similarity

mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def eye_aspect_ratio(pts):
    p1, p2, p3, p4, p5, p6 = pts
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)
    h = np.linalg.norm(p1 - p4)
    if h == 0:
        return 0.0
    return (v1 + v2) / (2.0 * h)

def compute_ear(face_landmarks, w, h):
    def get_points(indices):
        return np.array([[face_landmarks[i].x * w, face_landmarks[i].y * h] for i in indices], dtype=np.float32)
    left = get_points(LEFT_EYE)
    right = get_points(RIGHT_EYE)
    return (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0

def main():
    init_db()
    user_ids, names, known_embs = load_users_and_embeddings()
    if not known_embs:
        print("Aucun utilisateur enrôlé. Lance enroll.py d'abord.")
        return

    engine = FaceEngine(conf_threshold=0.6)

    cap = cv2.VideoCapture(0)

    # Seuils
    SIM_THRESHOLD = 0.55      # cos-sim (plus haut = plus strict)
    EAR_THRESHOLD = 0.20      # clignement
    BLINKS_REQUIRED = 1
    COOLDOWN_SECONDS = 10

    blink_count = 0
    eye_was_closed = False

    last_logged = {}  # user_id -> datetime

    with mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True) as face_mesh, \
         mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Liveness (clignement)
            live_ok = False
            mesh_results = face_mesh.process(rgb)
            if mesh_results.multi_face_landmarks:
                face_lms = mesh_results.multi_face_landmarks[0].landmark
                ear = compute_ear(face_lms, w, h)

                if ear < EAR_THRESHOLD and not eye_was_closed:
                    eye_was_closed = True
                elif ear >= EAR_THRESHOLD and eye_was_closed:
                    eye_was_closed = False
                    blink_count += 1

                if blink_count >= BLINKS_REQUIRED:
                    live_ok = True

                cv2.putText(frame, f"EAR:{ear:.2f} blinks:{blink_count}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
            else:
                cv2.putText(frame, "No FaceMesh", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

            # Détection visage + embedding
            boxes = engine.detect_faces(frame)

            recognized = None  # (uid, name, sim, (x1,y1,x2,y2))
            if boxes:
                x1, y1, x2, y2, conf = sorted(
                    boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True
                )[0]
                face = frame[y1:y2, x1:x2]
                if face.size != 0:
                    emb = engine.get_embedding(face)

                    # Match
                    sims = [cosine_similarity(emb, k) for k in known_embs]
                    best_idx = int(np.argmax(sims))
                    best_sim = float(sims[best_idx])

                    if best_sim >= SIM_THRESHOLD:
                        recognized = (user_ids[best_idx], names[best_idx], best_sim, (x1,y1,x2,y2))

                    # draw face box
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, f"detConf:{conf:.2f}", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # Détection main levée
            hand_raised = False
            hand_results = hands.process(rgb)
            if recognized and hand_results.multi_hand_landmarks:
                uid, uname, sim, (x1,y1,x2,y2) = recognized
                face_top_norm = y1 / h
                for hlms in hand_results.multi_hand_landmarks:
                    wrist_y = hlms.landmark[0].y
                    if wrist_y < face_top_norm:
                        hand_raised = True
                        break

            # Affichage + pointage
            if recognized:
                uid, uname, sim, (x1,y1,x2,y2) = recognized
                cv2.putText(frame, f"{uname} sim={sim:.2f}", (x1, y2+25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                status = []
                status.append("HAND_UP" if hand_raised else "HAND_DOWN")
                status.append("LIVE_OK" if live_ok else "LIVE_NO")
                cv2.putText(frame, " | ".join(status), (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                now = datetime.now()
                can_log = True
                if uid in last_logged:
                    if (now - last_logged[uid]).total_seconds() < COOLDOWN_SECONDS:
                        can_log = False

                if hand_raised and live_ok and can_log:
                    ts = datetime.now().isoformat(timespec="seconds")
                    log_attendance(uid, ts, sim)
                    last_logged[uid] = now
                    blink_count = 0  # reset
                    cv2.putText(frame, "POINTAGE ENREGISTRE", (10, 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 3)
            else:
                cv2.putText(frame, "Non reconnu", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

            cv2.imshow("Attendance", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()