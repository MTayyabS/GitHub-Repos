import cv2
import os
import numpy as np
import mediapipe as mp
import time

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Save folder
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "gesture_data_63")
os.makedirs(DATA_DIR, exist_ok=True)

# Config
NUM_FRAMES = 20

# Camera
cap = cv2.VideoCapture(0)
print("[INFO] Press a key (a, b, d, etc.) to start recording 20 frames for that gesture.")
print("[INFO] Press ESC to quit.")

recording = False
frame_count = 0
current_label = ""
data = []

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # Draw landmarks if present
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Status overlay
    cv2.putText(frame, f"Recording: {recording} | Label: {current_label} | Frame: {frame_count}/{NUM_FRAMES}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if recording else (0, 0, 255), 2)

    # Show webcam window
    cv2.imshow("Hand Data Collection", frame)

    key = cv2.waitKey(1)

    if key == 27:  # ESC
        print("[INFO] Exiting...")
        break

    if key != -1 and not recording:
        current_label = chr(key).lower()
        print(f"[INFO] Recording gesture '{current_label}' for {NUM_FRAMES} frames...")
        recording = True
        frame_count = 0
        data = []

    if recording and results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])
        if len(landmarks) == 63:
            data.append(landmarks)
            frame_count += 1

        if frame_count >= NUM_FRAMES:
            folder = os.path.join(DATA_DIR, current_label)
            os.makedirs(folder, exist_ok=True)
            file_path = os.path.join(folder, f"{int(time.time())}.npy")
            np.save(file_path, np.array(data))
            print(f"[INFO] Saved {NUM_FRAMES} frames for gesture '{current_label}' at {file_path}")
            recording = False
            data = []

cap.release()
cv2.destroyAllWindows()
