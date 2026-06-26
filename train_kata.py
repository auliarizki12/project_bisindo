import numpy as np
import os

from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

# ==========================
# LOAD DATASET
# ==========================

X = np.load("processed/words_X.npy")
y = np.load("processed/words_y.npy")

actions = np.array([
    "Anak",
    "Asal",
    "Sabar",
    "Ramah",
    "Sekian"
])

print("X Shape :", X.shape)
print("y Shape :", y.shape)

# ==========================
# PREPROCESSING
# ==========================

y = to_categorical(y).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42
)

# ==========================
# MODEL LSTM
# ==========================

model = Sequential()

model.add(
    LSTM(
        64,
        return_sequences=True,
        activation='relu',
        input_shape=(X.shape[1], X.shape[2])
    )
)

model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(
    LSTM(
        128,
        return_sequences=False,
        activation='relu'
    )
)

model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

model.add(
    Dense(
        actions.shape[0],
        activation='softmax'
    )
)

model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

# ==========================
# CALLBACK
# ==========================

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.0001
)

# ==========================
# TRAINING
# ==========================

print(f"Training {X_train.shape[0]} data...")

model.fit(
    X_train,
    y_train,
    epochs=200,
    batch_size=16,
    validation_data=(X_test, y_test),
    callbacks=[
        early_stop,
        reduce_lr
    ]
)

# ==========================
# SIMPAN
# ==========================

os.makedirs("models", exist_ok=True)

model.save("models/words_model.h5")

np.save(
    "models/words_labels.npy",
    actions
)

print("\nModel berhasil disimpan")

print("Input Shape Model:")
print(model.input_shape)