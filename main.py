import cv2
import mediapipe as mp
import os
import time
import webbrowser

# ===================== CONFIG =====================
IMAGE_PATH = "image.jpg"
VIDEO_PATH = "video.mp4"

# YouTube AUTOPLAY + EMBED
YOUTUBE_URL = "https://www.youtube.com/watch?v=TVUPpmkrvVw&autoplay=1&mute=1"

# Force Google Chrome
CHROME_PATH = "C:/Program Files/Google/Chrome/Application/chrome.exe %s"
# If Chrome doesn't open, comment above and use below
# CHROME_PATH = "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe %s"

ACTION_DELAY = 3

# ===================== MEDIAPIPE =====================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
last_action_time = 0

# ===================== FINGER COUNT =====================
def count_fingers(hand_landmarks):
    fingers = []

    # Thumb
    fingers.append(
        1 if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x else 0
    )

    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(
            1 if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y else 0
        )

    return sum(fingers)

# ===================== MAIN LOOP =====================
while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            finger_count = count_fingers(hand)

            cv2.putText(
                frame,
                f"Fingers: {finger_count}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.3,
                (0, 255, 0),
                3
            )

            if time.time() - last_action_time > ACTION_DELAY:

                # ✊ 0 fingers → YouTube in Chrome (AUTOPLAY)
                if finger_count == 0:
                    webbrowser.get(CHROME_PATH).open(YOUTUBE_URL)
                    last_action_time = time.time()

                # ✋ 4 fingers → Open local video
                elif finger_count == 4:
                    os.startfile(VIDEO_PATH)
                    last_action_time = time.time()

                # ✋ 5 fingers → Open image
                elif finger_count == 5:
                    os.startfile(IMAGE_PATH)
                    last_action_time = time.time()

    cv2.imshow("Hand Gesture Control System", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

