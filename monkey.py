import cv2
import mediapipe as mp

# ------------------ LOAD MONKEY IMAGES ------------------ #
# Rename your images and place them in the same folder as this file
IMAGES = {
    "neutral": cv2.imread("neutral.jpg"),
    "smile": cv2.imread("smile.jpg"),
    "shocked": cv2.imread("shocked.jpg"),
    "wink": cv2.imread("wink.jpg"),
    "finger": cv2.imread("finger.jpg")
}

def show_monkey(name):
    """Displays the selected monkey image."""
    img = IMAGES.get(name)
    if img is not None:
        cv2.imshow("Monkey Reaction", img)


# ------------------ MEDIAPIPE MODELS ------------------ #
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

face_model = mp_face.FaceMesh(refine_landmarks=True)
hand_model = mp_hands.Hands(max_num_hands=1)


# ------------------ START WEBCAM ------------------ #
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_result = face_model.process(rgb)
    hand_result = hand_model.process(rgb)

    action = "neutral"  # default

    # ---------------- FACE EXPRESSIONS ---------------- #
    if face_result.multi_face_landmarks:
        face = face_result.multi_face_landmarks[0].landmark

        # Lip points
        top_lip = face[13].y
        bottom_lip = face[14].y
        mouth_gap = abs(top_lip - bottom_lip)

        # Eye points for wink detection
        left_eye_top = face[159].y
        left_eye_bottom = face[145].y
        eye_gap = abs(left_eye_top - left_eye_bottom)

        # Smile detection
        if mouth_gap > 0.03:
            action = "smile"

        # Shocked (mouth very open)
        if mouth_gap > 0.06:
            action = "shocked"

        # Wink detection
        if eye_gap < 0.01:
            action = "wink"

    # ---------------- HAND GESTURE: FINGER UP ---------------- #
    if hand_result.multi_hand_landmarks:
        hand = hand_result.multi_hand_landmarks[0].landmark

        index_tip = hand[mp_hands.HandLandmark.INDEX_FINGER_TIP].y
        index_dip = hand[mp_hands.HandLandmark.INDEX_FINGER_DIP].y

        # finger raised
        if index_tip < index_dip:
            action = "finger"

    # ---------------- DISPLAY MONKEY IMAGE ---------------- #
    show_monkey(action)

    cv2.imshow("Live Video", frame)

    # ESC key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
