import cv2
import numpy as np
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"

PROTO = str(MODELS_DIR / "deploy.prototxt")
FACE_MODEL = str(MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel")
EMB_MODEL = str(MODELS_DIR / "openface.nn4.small2.v1.t7")

class FaceEngine:
    def __init__(self, conf_threshold=0.6):
        self.detector = cv2.dnn.readNetFromCaffe(PROTO, FACE_MODEL)
        self.embedder = cv2.dnn.readNetFromTorch(EMB_MODEL)
        self.conf_threshold = conf_threshold

    def detect_faces(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame_bgr, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0)
        )
        self.detector.setInput(blob)
        detections = self.detector.forward()

        boxes = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            boxes.append((x1, y1, x2, y2, conf))
        return boxes

    def get_embedding(self, face_bgr):
        face_blob = cv2.dnn.blobFromImage(
            face_bgr, 1.0 / 255, (96, 96),
            (0, 0, 0), swapRB=True, crop=False
        )
        self.embedder.setInput(face_blob)
        vec = self.embedder.forward()
        emb = vec.flatten().astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))