import cv2

def main():
    # Charger le classificateur pré-entraîné de visages fourni nativement par OpenCV
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Initialiser la caméra
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convertir en niveaux de gris (nécessaire pour la détection Haar Cascades)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Détecter les visages
        # scaleFactor et minNeighbors permettent d'ajuster la sensibilité de la détection
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        # Le nombre de visages détectés correspond à la longueur de la liste 'faces'
        count = len(faces)

        # Dessiner les rectangles autour des visages détectés
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Afficher le compteur sur l'image
        cv2.putText(frame, f"Nombre de personnes (visages): {count}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # Afficher le rendu
        cv2.imshow("Comptage de personnes", frame)
        
        # Quitter avec la touche 'q'
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()