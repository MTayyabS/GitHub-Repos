import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import os
from collections import deque, Counter
import math

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

prediction_history = deque(maxlen=3)
CONFIDENCE_THRESHOLD = 0.7

# Load trained gesture model
model = joblib.load(os.path.join(PROJECT_ROOT, "models", "gesture_model_mlp.pkl"))
label_encoder = joblib.load(os.path.join(PROJECT_ROOT, "models", "label_encoder.pkl"))

# Setup Mediapipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Bright thick colors for drawing
colors = [(255, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (0, 128, 255)]
color_index = 0
draw_color = colors[color_index]

canvas = np.zeros((480, 640, 3), dtype=np.uint8)

frame_buffer = []
predicted_gesture = None
drawing = False
erasing = False
last_pos = None

box_size = 50
spacing = 10
start_x = 10
start_y = 400
last_color_change_time = time.time()

#Threshold to consider fingers "pinched"
PINCH_DISTANCE_THRESHOLD = 0.04

def extract_hand_features(hand_landmarks):
    return [val for lm in hand_landmarks.landmark for val in (lm.x, lm.y, lm.z)]

def calculate_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    cursor_x, cursor_y = None, None

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            features = extract_hand_features(handLms)
            frame_buffer.append(features)

            index_tip = handLms.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = handLms.landmark[mp_hands.HandLandmark.THUMB_TIP]

            cursor_x = int(index_tip.x * w)
            cursor_y = int(index_tip.y * h)

            # Draw tracking cursor dot on webcam feed
            if cursor_x is not None and cursor_y is not None:
                cv2.circle(frame, (cursor_x, cursor_y), 8, (0, 255, 255), -1)

            # Hybrid logic: Activate 'drawing' if fingers are close
            pinch_distance = calculate_distance(index_tip, thumb_tip)
            pinch_trigger = pinch_distance < PINCH_DISTANCE_THRESHOLD

            if len(frame_buffer) == 20:
                input_vector = np.array(frame_buffer).flatten().reshape(1, -1)
                probs = model.predict_proba(input_vector)[0]
                max_conf = max(probs)
                predicted_index = np.argmax(probs)

                if max_conf > CONFIDENCE_THRESHOLD:
                    gesture = label_encoder.inverse_transform([predicted_index])[0]
                    prediction_history.append(gesture)

                    if 'p' in prediction_history:
                        drawing = False
                        erasing = False
                        predicted_gesture = 'p'
                    else:
                        predicted_gesture = Counter(prediction_history).most_common(1)[0][0]

                        # Override or combine with pinch gesture
                        if predicted_gesture == 'd' or pinch_trigger:
                            drawing = True
                            erasing = False
                        elif predicted_gesture == 'e':
                            drawing = False
                            erasing = True
                        elif predicted_gesture == 'x':
                            print("Exiting...")
                            cap.release()
                            cv2.destroyAllWindows()
                            exit()

                    print(f"✅ Gesture: {predicted_gesture} | Confidence: {max_conf:.2f}")
                else:
                    print(f"⚠️ Low confidence ({max_conf:.2f}) — skipping frame.")

                frame_buffer = []

            # Get index finger coords again for drawing
            x, y = int(index_tip.x * w), int(index_tip.y * h)

            # Check if hovering over a color box
            for i, color in enumerate(colors):
                box_x1 = start_x + i * (box_size + spacing)
                box_y1 = start_y
                box_x2 = box_x1 + box_size
                box_y2 = box_y1 + box_size

                if box_x1 < x < box_x2 and box_y1 < y < box_y2:
                    if time.time() - last_color_change_time > 2:
                        color_index = i
                        draw_color = colors[color_index]
                        last_color_change_time = time.time()
                        print(f"🎨 Color changed to {draw_color}")

            # Drawing/Erasing logic
            if drawing:
                if last_pos is not None:
                    cv2.line(canvas, last_pos, (x, y), draw_color, thickness=8)
                last_pos = (x, y)
            elif erasing:
                cv2.circle(canvas, (x, y), 40, (0, 0, 0), -1)
                last_pos = None
            else:
                last_pos = None

    # Draw color boxes
    for i, color in enumerate(colors):
        box_x1 = start_x + i * (box_size + spacing)
        box_y1 = start_y
        cv2.rectangle(frame, (box_x1, box_y1), (box_x1 + box_size, box_y1 + box_size), color, -1)
        if i == color_index:
            cv2.rectangle(frame, (box_x1, box_y1), (box_x1 + box_size, box_y1 + box_size), (255, 255, 255), 2)

    if predicted_gesture:
        cv2.putText(frame, f"Gesture: {predicted_gesture}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

    cv2.imshow("Webcam Feed (Reference)", frame)
    cv2.imshow("✏️ Virtual Canvas", canvas)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Exiting by keyboard")
        break

cap.release()
cv2.destroyAllWindows()

#Complete Code