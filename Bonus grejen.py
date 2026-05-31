import cv2
import tensorflow as tf
import numpy as np
import os
import keras

# Load model
model = keras.models.load_model("models/emotion_model.keras")

# Class names
class_names = os.listdir("data/FER-2013/test")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Start webcam
print("starting web cam")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()
print("starting loop")
while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame")
        break

    # Convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    # Loop through all detected faces
    for (x, y, w, h) in faces:

        # Crop face
        padding = 65

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(gray.shape[1], x + w + padding)
        y2 = min(gray.shape[0], y + h + padding)

        face = gray[y1:y2, x1:x2]

        # Resize for model
        face_resized = cv2.resize(face, (48, 48))

        # Normalize
        face_resized = face_resized / 255.0

        # Add channel dimension
        face_resized = np.expand_dims(face_resized, axis=-1)

        # Add batch dimension
        face_resized = np.expand_dims(face_resized, axis=0)

        # Predict emotion
        prediction = model.predict(face_resized, verbose=0)

        predicted_class = class_names[np.argmax(prediction)]

        confidence = np.max(prediction) * 100

        text = f"{predicted_class} ({confidence:.1f}%)"

        # Draw red rectangle
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
            )

        # Put text above face
        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Show webcam
    cv2.imshow("Emotion Detection", frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()