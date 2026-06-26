from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib

from tensorflow.keras.models import load_model

app = Flask(__name__)

# =====================================
# LOAD MODEL HURUF
# =====================================

huruf_model = joblib.load(
    "model_huruf.pkl"
)

huruf_scaler = joblib.load(
    "scaler_huruf.pkl"
)

huruf_encoder = joblib.load(
    "encoder_huruf.pkl"
)

# =====================================
# LOAD MODEL ANGKA
# =====================================

angka_model = joblib.load(
    "model_angka.pkl"
)

angka_scaler = joblib.load(
    "scaler_angka.pkl"
)

angka_encoder = joblib.load(
    "encoder_angka.pkl"
)

# =====================================
# LOAD MODEL KATA
# =====================================

kata_model = load_model(
    "models/words_model.h5"
)

kata_labels = np.load(
    "models/words_labels.npy",
    allow_pickle=True
)

print("\n====================")
print("LABEL KATA")
print("====================")
print(kata_labels)
print("====================\n")

# =====================================
# BUFFER
# =====================================

sequence_buffer = []

last_word_prediction = "-"

# =====================================
# HOME
# =====================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )

# =====================================
# PREDICT
# =====================================

@app.route(
    "/predict",
    methods=["POST"]
)
def predict():

    global sequence_buffer
    global last_word_prediction

    try:

        data = request.get_json()

        mode = data.get(
            "mode",
            ""
        )

        landmarks = data.get(
            "landmarks",
            []
        )

        # =================================
        # HURUF
        # =================================

        if mode == "huruf":

            if len(landmarks) != 126:

                return jsonify({

                    "prediction":"-",
                    "confidence":0

                })

            X = np.array(
                landmarks,
                dtype=np.float32
            ).reshape(1, -1)

            X = huruf_scaler.transform(X)

            probs = (
                huruf_model
                .predict_proba(X)[0]
            )

            idx = np.argmax(
                probs
            )

            prediction = (
                huruf_encoder
                .inverse_transform(
                    [idx]
                )[0]
            )

            confidence = float(
                probs[idx]
            )

            if confidence < 0.50:

                prediction = (
                    "Tidak Dikenali"
                )

            return jsonify({

                "prediction":
                str(prediction),

                "confidence":
                round(
                    confidence * 100,
                    2
                )

            })

        # =================================
        # ANGKA
        # =================================

        elif mode == "angka":

            if len(landmarks) != 63:

                return jsonify({

                    "prediction":"-",
                    "confidence":0

                })

            X = np.array(
                landmarks,
                dtype=np.float32
            ).reshape(1, -1)

            X = angka_scaler.transform(X)

            probs = (
                angka_model
                .predict_proba(X)[0]
            )

            idx = np.argmax(
                probs
            )

            prediction = (
                angka_encoder
                .inverse_transform(
                    [idx]
                )[0]
            )

            confidence = float(
                probs[idx]
            )

            if confidence < 0.50:

                prediction = (
                    "Tidak Dikenali"
                )

            return jsonify({

                "prediction":
                str(prediction),

                "confidence":
                round(
                    confidence * 100,
                    2
                )

            })

        # =================================
        # KATA
        # =================================

        elif mode == "kata":

            if len(landmarks) != 126:

                return jsonify({

                    "prediction":"-",

                    "confidence":0,

                    "frame":0

                })

            sequence_buffer.append(
                landmarks
            )

            sequence_buffer = (
                sequence_buffer[-30:]
            )

            print(
                "FRAME:",
                len(sequence_buffer)
            )

            if len(sequence_buffer) < 30:

                return jsonify({

                    "prediction":
                    last_word_prediction,

                    "confidence":
                    0,

                    "frame":
                    len(sequence_buffer)

                })

            X = np.expand_dims(

                np.array(

                    sequence_buffer,

                    dtype=np.float32

                ),

                axis=0

            )

            probs = (
                kata_model.predict(
                    X,
                    verbose=0
                )[0]
            )

            idx = np.argmax(
                probs
            )

            prediction = str(
                kata_labels[idx]
            )

            confidence = float(
                probs[idx]
            )

            print(
                "PREDIKSI:",
                prediction
            )

            print(
                "CONFIDENCE:",
                confidence
            )

            if confidence >= 0.70:

                last_word_prediction = (
                    prediction
                )

            return jsonify({

                "prediction":
                last_word_prediction,

                "confidence":
                round(
                    confidence * 100,
                    2
                ),

                "frame":
                len(sequence_buffer)

            })

        # =================================
        # DEFAULT
        # =================================

        return jsonify({

            "prediction":"-",
            "confidence":0

        })

    except Exception as e:

        print(
            "\nERROR:",
            e,
            "\n"
        )

        return jsonify({

            "prediction":
            "ERROR",

            "confidence":
            0

        })

# =====================================
# RESET BUFFER
# =====================================

@app.route(
    "/reset_sequence",
    methods=["POST"]
)
def reset_sequence():

    global sequence_buffer
    global last_word_prediction

    sequence_buffer = []

    last_word_prediction = "-"

    return jsonify({

        "status":"reset"

    })

# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True,

        threaded=True

    )