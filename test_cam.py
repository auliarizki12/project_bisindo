import cv2
import mediapipe as mp
import numpy as np
import joblib
import time

from collections import Counter
from tensorflow.keras.models import load_model

# =====================================
# PILIH MODE
# =====================================

print("\n====================")
print("PILIH MODE")
print("====================")
print("1. Huruf (A-Z)")
print("2. Angka (0-9)")
print("3. Kata")
print("====================")

pilihan = input("\nMasukkan pilihan (1/2/3): ")

# =====================================
# LOAD MODEL
# =====================================

is_word_model = False
is_number_model = False

if pilihan == "1":

    model = joblib.load("model_huruf.pkl")
    scaler = joblib.load("scaler_huruf.pkl")
    encoder = joblib.load("encoder_huruf.pkl")

    judul = "Pengenalan Huruf"

elif pilihan == "2":

    model = joblib.load("model_angka.pkl")
    scaler = joblib.load("scaler_angka.pkl")
    encoder = joblib.load("encoder_angka.pkl")

    judul = "Pengenalan Angka"
    is_number_model = True

elif pilihan == "3":

    model = load_model("models/words_model.h5")

    labels = np.load(
        "models/words_labels.npy",
        allow_pickle=True
    )

    judul = "Pengenalan Kata"

    is_word_model = True

else:
    exit()

# =====================================
# MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# =====================================
# WEBCAM
# =====================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# =====================================
# VARIABLE
# =====================================

BUFFER_SIZE = 30

pred_buffer = []

stable_prediction = "-"

sequence = []

confidence = 0.0

prev_time = time.time()

# smoothing

prev_landmarks = None
ALPHA = 0.7

# =====================================
# MEDIAPIPE
# =====================================

with mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=2,

    model_complexity=1,

    min_detection_confidence=0.8,

    min_tracking_confidence=0.8

) as hands:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        confidence = 0.0

        if result.multi_hand_landmarks:

            # =====================================
            # DRAW LANDMARK
            # =====================================

            for hand_landmarks in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

            # =====================================
            # MODE KATA
            # =====================================

            if is_word_model:

                landmarks = []

                for hand_landmarks in result.multi_hand_landmarks:

                    for lm in hand_landmarks.landmark:

                        landmarks.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                while len(landmarks) < 126:

                    landmarks.extend([
                        0.0,
                        0.0,
                        0.0
                    ])

                landmarks = landmarks[:126]

                sequence.append(landmarks)

                sequence = sequence[-30:]

                prediction = "Menunggu..."

                if len(sequence) == 30:

                    X = np.expand_dims(
                        np.array(sequence),
                        axis=0
                    )

                    probs = model.predict(
                        X,
                        verbose=0
                    )[0]

                    idx = np.argmax(probs)

                    prediction = labels[idx]

                    confidence = float(
                        probs[idx]
                    )

            # =====================================
            # MODE ANGKA
            # =====================================

            elif is_number_model:

                hand = result.multi_hand_landmarks[0]

                landmarks = []

                for lm in hand.landmark:

                    landmarks.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

                curr = np.array(
                    landmarks
                )

                if prev_landmarks is None:

                    prev_landmarks = curr

                else:

                    prev_landmarks = (
                        ALPHA * prev_landmarks
                        + (1 - ALPHA) * curr
                    )

                X = prev_landmarks.reshape(
                    1,
                    -1
                )

                X = scaler.transform(X)

                probs = model.predict_proba(
                    X
                )[0]

                idx = np.argmax(probs)

                prediction = (
                    encoder.inverse_transform(
                        [idx]
                    )[0]
                )

                confidence = float(
                    probs[idx]
                )

            # =====================================
            # MODE HURUF
            # =====================================

            else:

                left_hand = None
                right_hand = None

                for hand_landmarks, handedness in zip(
                    result.multi_hand_landmarks,
                    result.multi_handedness
                ):

                    hand_label = (
                        handedness
                        .classification[0]
                        .label
                    )

                    if hand_label == "Left":

                        left_hand = hand_landmarks

                    else:

                        right_hand = hand_landmarks

                landmarks = []

                # LEFT

                if left_hand:

                    for lm in left_hand.landmark:

                        landmarks.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                else:

                    landmarks.extend(
                        [0.0] * 63
                    )

                # RIGHT

                if right_hand:

                    for lm in right_hand.landmark:

                        landmarks.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                else:

                    landmarks.extend(
                        [0.0] * 63
                    )

                curr = np.array(
                    landmarks
                )

                if prev_landmarks is None:

                    prev_landmarks = curr

                else:

                    prev_landmarks = (
                        ALPHA * prev_landmarks
                        + (1 - ALPHA) * curr
                    )

                X = prev_landmarks.reshape(
                    1,
                    -1
                )

                X = scaler.transform(X)

                probs = model.predict_proba(
                    X
                )[0]

                idx = np.argmax(probs)

                prediction = (
                    encoder.inverse_transform(
                        [idx]
                    )[0]
                )

                confidence = float(
                    probs[idx]
                )

            # =====================================
            # FILTER
            # =====================================

            if confidence < 0.85:

                prediction = "Tidak Dikenali"

            pred_buffer.append(
                prediction
            )

            if len(pred_buffer) > BUFFER_SIZE:

                pred_buffer.pop(0)

            stable_prediction = (
                Counter(pred_buffer)
                .most_common(1)[0][0]
            )

        else:

            pred_buffer.clear()

            sequence.clear()

            stable_prediction = "-"

            prev_landmarks = None

        # =====================================
        # FPS
        # =====================================

        curr_time = time.time()

        fps = int(
            1 / max(
                curr_time - prev_time,
                0.0001
            )
        )

        prev_time = curr_time

        # =====================================
        # UI
        # =====================================

        cv2.putText(
            frame,
            f"Prediksi : {stable_prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"Conf : {confidence:.2f}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS : {fps}",
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            judul,
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()