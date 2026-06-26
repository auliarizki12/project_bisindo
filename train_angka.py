import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(
    "dataset_angka.csv"
)

df["label"] = (
    df["label"]
    .astype(str)
)

print(
    "Jumlah Data :",
    len(df)
)

print(
    "Jumlah Fitur :",
    len(df.columns) - 1
)

print(
    "Kelas :",
    sorted(
        df["label"].unique()
    )
)

# =========================
# FEATURE & LABEL
# =========================

X = df.drop(
    columns=["label"]
)

y = df["label"]

# =========================
# VALIDASI DATA
# =========================

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

valid_rows = (
    ~X.isna().any(axis=1)
)

X = X[valid_rows]
y = y[valid_rows]

print(
    "Data Valid :",
    len(X)
)

# =========================
# ENCODE LABEL
# =========================

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(
    y
)

# =========================
# SPLIT DATA
# =========================

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )
)

print(
    "Train :",
    len(X_train)
)

print(
    "Test :",
    len(X_test)
)

# =========================
# NORMALISASI
# =========================

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_test = scaler.transform(
    X_test
)

# =========================
# MODEL MLP
# =========================

model = MLPClassifier(

    hidden_layer_sizes=(
        128,
        64,
        32
    ),

    activation="relu",

    solver="adam",

    learning_rate="adaptive",

    max_iter=500,

    random_state=42,

    early_stopping=True,

    validation_fraction=0.1,

    verbose=True
)

print(
    "\nTraining Model Angka...\n"
)

model.fit(
    X_train,
    y_train
)

# =========================
# EVALUASI
# =========================

pred = model.predict(
    X_test
)

acc = accuracy_score(
    y_test,
    pred
)

print("\n====================")
print(
    "AKURASI :",
    round(
        acc * 100,
        2
    ),
    "%"
)
print("====================\n")

print(
    classification_report(
        y_test,
        pred,
        target_names=[
            str(c)
            for c in encoder.classes_
        ]
    )
)

# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(
    y_test,
    pred
)

print("\nConfusion Matrix:\n")
print(cm)

# =========================
# SAVE MODEL
# =========================

joblib.dump(
    model,
    "model_angka.pkl"
)

joblib.dump(
    scaler,
    "scaler_angka.pkl"
)

joblib.dump(
    encoder,
    "encoder_angka.pkl"
)

print("\n====================")
print("MODEL BERHASIL DISIMPAN")
print("====================")
print("model_angka.pkl")
print("scaler_angka.pkl")
print("encoder_angka.pkl")

print(
    "\nJumlah fitur model :",
    scaler.n_features_in_
)