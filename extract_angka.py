import os
import cv2
import mediapipe as mp
import pandas as pd

# =========================
# PATH
# =========================

DATASET_PATH = r"D:\semester6\praktikum_computervision\projeect\dataset\angka"

OUTPUT_CSV = "dataset_angka.csv"

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands

data = []

with mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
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

            results = hands.process(
                rgb
            )

            if results.multi_hand_landmarks:

                hand_landmarks = (
                    results.multi_hand_landmarks[0]
                )

                row = []

                for lm in hand_landmarks.landmark:

                    row.extend([
                        lm.x,
                        lm.y,
                        lm.z
                    ])

                row.append(label)

                data.append(row)

# =========================
# HEADER
# =========================

columns = []

for i in range(21):

    columns.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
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