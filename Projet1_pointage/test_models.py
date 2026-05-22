import cv2

detector = cv2.dnn.readNetFromCaffe(
    "models/deploy.prototxt",
    "models/res10_300x300_ssd_iter_140000.caffemodel"
)
embedder = cv2.dnn.readNetFromTorch("models/openface.nn4.small2.v1.t7")

print("OK: modèles chargés")