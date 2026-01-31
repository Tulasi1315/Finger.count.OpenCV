
import cv2
import mediapipe as mp

# MediaPipe modules
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
cap = cv2.VideoCapture(0)

# Function to detect which fingers are up
def fingers_up(lm):
    fingers = [] 
    fingers.append(lm[4].x > lm[3].x)      # thumb
    fingers.append(lm[8].y < lm[6].y)      # index
    fingers.append(lm[12].y < lm[10].y)    # middle
    fingers.append(lm[16].y < lm[14].y)    # ring
    fingers.append(lm[20].y < lm[18].y)    # pinky
    return fingers

# Size for black rectangle
rect_w, rect_h = 150, 150  # smaller square

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # Calculate top-right position
    frame_h, frame_w, _ = frame.shape
    rect_x = frame_w - rect_w - 20  # 20 px margin from right
    rect_y = 20                      # 20 px margin from top

    # Draw black rectangle
    cv2.rectangle(frame, (rect_x, rect_y), (rect_x + rect_w, rect_y + rect_h), (0,0,0), -1)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
           
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        lm = result.multi_hand_landmarks[0].landmark
        fingers = fingers_up(lm)
        count = fingers.count(True)

        
        text = str(count)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.5
        thickness = 3
        (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
        text_x = rect_x + (rect_w - text_width) // 2
        text_y = rect_y + (rect_h + text_height) // 2
        cv2.putText(frame, text, (text_x, text_y), font, font_scale, (255), thickness)

    cv2.imshow("Finger Counter Top-Right", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


