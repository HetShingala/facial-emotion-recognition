# ============================================
# Real-Time Facial Emotion Detection
# ============================================

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ============================================
# Load Trained Model
# ============================================

model = load_model('emotion_model.h5')

# ============================================
# Emotion Labels
# ============================================

label_map_inv = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'neutral',
    5: 'sad',
    6: 'surprise'
}

# ============================================
# Load Face Detector
# ============================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ============================================
# Start Webcam
# ============================================

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Cannot access webcam")
    exit()

print("Webcam Started Successfully!")

# ============================================
# Real-Time Detection Loop
# ============================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Face ROI
        roi = gray[y:y+h, x:x+w]

        # Resize to model input size
        roi = cv2.resize(roi, (48, 48))

        # Normalize
        roi = roi.reshape(1, 48, 48, 1) / 255.0

        # Predict
        prediction = model.predict(roi, verbose=0)

        emotion = label_map_inv[np.argmax(prediction)]

        # Draw Rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Emotion Text
        cv2.putText(
            frame,
            emotion,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

    # Show Frame
    cv2.imshow("Facial Emotion Recognition", frame)

    # Quit using Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================================
# Cleanup
# ============================================

cap.release()
cv2.destroyAllWindows()