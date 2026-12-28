import os
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
FACE_FILE = os.path.join(HERE, "yunus_features.npy")
THRESHOLD = 0.40   # HIGHER score = better match; raise this to be stricter


def get_model(name):
    path = os.path.join(HERE, os.path.basename(name))
    if not os.path.exists(path):
        print("Downloading", os.path.basename(name), "- please wait...")
        urllib.request.urlretrieve(BASE + name, path + ".part")
        os.replace(path + ".part", path)
    return path


detector = cv2.FaceDetectorYN.create(get_model(DETECTOR), "", (320, 320), 0.8)
recognizer = cv2.FaceRecognizerSF.create(get_model(RECOGNIZER), "")

camera = cv2.VideoCapture(0)
known = list(np.load(FACE_FILE)) if os.path.exists(FACE_FILE) else []
frame_number = 0

while True:
    ok, frame = camera.read()
    if not ok:
        print("Camera not working")
        break
    frame_number += 1
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    faces = [] if faces is None else faces
    enrolling = len(known) < 20
    results = []

    for face in faces:
        feature = recognizer.feature(recognizer.alignCrop(frame, face))
        if enrolling:
            # learn only when one face is visible, every 5th frame
            if len(faces) == 1 and frame_number % 5 == 0:
                known.append(feature.flatten().copy())
                if len(known) == 20:
                    np.save(FACE_FILE, np.array(known))
            text = f"Learning {len(known)}/20"
        else:
            scores = [recognizer.match(feature, k.reshape(1, -1),
                                       cv2.FaceRecognizerSF_FR_COSINE)
                      for k in known]
            score = float(np.mean(sorted(scores)[-3:]))
            name = "Yunus" if score >= THRESHOLD else "Unknown"
            text = f"{name} {score:.2f}"
        results.append((face[:4].astype(int), text))

    for (x, y, w, h), text in results:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Deep recognition - press Q to stop", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
