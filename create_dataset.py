import cv2
import os
import time
import sys

DATASET_PATH = "dataset"
FACE_SIZE = (200, 200)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def capture_faces(person_name):
    person_path = os.path.join(DATASET_PATH, person_name)
    os.makedirs(person_path, exist_ok=True)

    cap = cv2.VideoCapture(0)

    count = 0

    print(f"[INFO] Capturing for {person_name}...")

    # Capture up to 100 images
    while count < 100:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # We save the COLOR face crop for FaceNet
            face_color = frame[y:y+h, x:x+w]
            face_color = cv2.resize(face_color, FACE_SIZE)

            cv2.imwrite(f"{person_path}/{count}.jpg", face_color)
            count += 1

            cv2.rectangle(frame, (x,y),(x+w,y+h),(0,255,0),2)
            
            # Show progress on screen
            cv2.putText(frame, f"Capturing: {count}/100", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Capture", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"[INFO] Saved {count} images")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        name = sys.argv[1].strip()
    else:
        name = input("Enter name: ").strip()
    capture_faces(name)