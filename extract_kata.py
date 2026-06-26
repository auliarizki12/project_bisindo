import cv2
import numpy as np
import os
import mediapipe as mp

# ==========================
# KONFIGURASI
# ==========================

DATA_PATH = r'D:\semester6\praktikum_computervision\projeect\dataset\kata'
SAVE_PATH = r'processed'

words = [
    "Anak",
    "Asal",
    "Sabar",
    "Ramah",
    "Sekian"
]

sequence_length = 30

# ==========================
# MEDIAPIPE
# ==========================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================
# DATASET
# ==========================

sequences = []
labels = []

for idx, word in enumerate(words):

    word_path = os.path.join(DATA_PATH, word)

    videos = [
        f for f in os.listdir(word_path)
        if f.endswith(('.mp4', '.avi', '.mov'))
    ]

    print(f"Memproses {word} ({len(videos)} video)")

    for video_name in videos:

        video_path = os.path.join(word_path, video_name)

        cap = cv2.VideoCapture(video_path)

        window_frames = []

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            landmarks = []

            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    for lm in hand_landmarks.landmark:

                        landmarks.extend([
                            lm.x,
                            lm.y,
                            lm.z
                        ])

            # padding sampai 126 fitur
            while len(landmarks) < 126:
                landmarks.extend([0.0, 0.0, 0.0])

            landmarks = landmarks[:126]

            window_frames.append(landmarks)

        cap.release()

        if len(window_frames) >= sequence_length:

            sampled = np.array(
                window_frames[:sequence_length]
            )

            sequences.append(sampled)
            labels.append(idx)

os.makedirs(SAVE_PATH, exist_ok=True)

X = np.array(sequences)
y = np.array(labels)

np.save(os.path.join(SAVE_PATH, "words_X.npy"), X)
np.save(os.path.join(SAVE_PATH, "words_y.npy"), y)

print("\nSELESAI")
print("X Shape :", X.shape)
print("y Shape :", y.shape)