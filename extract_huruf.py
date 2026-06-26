import os
import cv2
import mediapipe as mp
import pandas as pd

# =========================
# PATH
# =========================

DATASET_PATH = r"D:\semester6\praktikum_computervision\projeect\dataset\huruf"

OUTPUT_CSV = "dataset_huruf.csv"

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands

data = []

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
) as hands:

    for label in os.listdir(DATASET_PATH):

        class_dir = os.path.join(
            DATASET_PATH,
            label
        )

        if not os.path.isdir(class_dir):
            continue

        print("Processing :", label)

        for img_name in os.listdir(class_dir):

            img_path = os.path.join(
                class_dir,
                img_name
            )

            img = cv2.imread(
                img_path
            )

            if img is None:
                continue

            rgb = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            result = hands.process(
                rgb
            )

            if result.multi_hand_landmarks:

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

                row = []

                # =====================
                # LEFT HAND
                # =====================

                if left_hand:

                    for lm in left_hand.landmark:

                        row.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                else:

                    row.extend(
                        [0.0] * 63
                    )

                # =====================
                # RIGHT HAND
                # =====================

                if right_hand:

                    for lm in right_hand.landmark:

                        row.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

                else:

                    row.extend(
                        [0.0] * 63
                    )

                row.append(label)

                data.append(row)

# =========================
# HEADER CSV
# =========================

columns = []

# LEFT HAND

for i in range(21):

    columns.extend([
        f"left_x{i}",
        f"left_y{i}",
        f"left_z{i}"
    ])

# RIGHT HAND

for i in range(21):

    columns.extend([
        f"right_x{i}",
        f"right_y{i}",
        f"right_z{i}"
    ])

columns.append("label")

# =========================
# SAVE CSV
# =========================

df = pd.DataFrame(
    data,
    columns=columns
)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n====================")
print("CSV BERHASIL DIBUAT")
print("====================")
print("File :", OUTPUT_CSV)
print("Total Data :", len(df))
print("Jumlah Fitur :", len(columns)-1)

