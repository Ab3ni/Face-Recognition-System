import cv2
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "my_faces", "Yunus")
os.makedirs(FOLDER, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
camera = cv2.VideoCapture(0)
count = 0

while count < 30:
    ok, frame = camera.read()
    if not ok:
        print("Camera not working")
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 1:
        x, y, w, h = faces[0]
        count += 1
        cv2.imwrite(os.path.join(FOLDER, f"{count}.jpg"), gray[y:y+h, x:x+w])
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"Photos: {count}/30", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Capture - press Q to stop", frame)
    if cv2.waitKey(300) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
print("Saved", count, "photos")
