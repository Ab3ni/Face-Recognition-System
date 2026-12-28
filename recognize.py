import cv2
import glob
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 45  # raise a little if you show as "Unknown"

paths = glob.glob(os.path.join(HERE, "my_faces", "Yunus", "*.jpg"))
if not paths:
    raise SystemExit("No photos found. Run capture.py first.")

photos = [cv2.resize(cv2.imread(p, 0), (200, 200)) for p in paths]
model = cv2.face.LBPHFaceRecognizer_create()
model.train(photos, np.zeros(len(photos), dtype=np.int32))

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
camera = cv2.VideoCapture(0)

while True:
    ok, frame = camera.read()
    if not ok:
        print("Camera not working")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for (x, y, w, h) in detector.detectMultiScale(gray, 1.3, 5):
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label, distance = model.predict(face)
        name = "Yunus" if distance < THRESHOLD else "Unknown"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} {distance:.0f}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Recognition - press Q to stop", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
