import cv2
from db import init_db, add_user, save_embedding
from vision import FaceEngine

def main():
    init_db()
    name = input("Nom de l'utilisateur à enregistrer: ").strip()
    if not name:
        print("Nom vide.")
        return

    user_id = add_user(name)
    engine = FaceEngine(conf_threshold=0.6)

    cap = cv2.VideoCapture(0)
    saved = 0

    print("Appuie sur 's' pour sauvegarder l'embedding, 'q' pour quitter.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes = engine.detect_faces(frame)
        if boxes:
            x1, y1, x2, y2, conf = sorted(
                boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True
            )[0]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, f"Face conf={conf:.2f}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"Saved: {saved}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow("Enroll", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if not boxes:
                print("Aucun visage détecté.")
                continue
            x1, y1, x2, y2, _ = sorted(
                boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True
            )[0]
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                print("Crop visage invalide.")
                continue
            emb = engine.get_embedding(face)
            save_embedding(user_id, emb)
            saved += 1
            print("Embedding sauvegardé.")

        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Terminé.")

if __name__ == "__main__":
    main()