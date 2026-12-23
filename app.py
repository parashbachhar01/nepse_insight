from flask import Flask, request, jsonify, send_file
from tensorflow.keras.models import load_model
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path
from tensorflow.keras.layers import Dense


BASE_DIR = Path(__file__).resolve().parent


# Models saved by newer Keras versions can include quantization_config in
# Dense layer configs. Older compatible runtimes reject it even when null.
_dense_init = Dense.__init__


def _compatible_dense_init(self, *args, quantization_config=None, **kwargs):
    _dense_init(self, *args, **kwargs)


Dense.__init__ = _compatible_dense_init


app = Flask(__name__)


# =====================================
# Load Saved Model and Required Files
# =====================================

MODEL_FILE = BASE_DIR / "nepse_lstm_model.keras"
SCALER_FILE = BASE_DIR / "scalers.pkl"
STOCK_FILE = BASE_DIR / "selected_stocks.pkl"
FEATURE_FILE = BASE_DIR / "features.pkl"
DATA_FILE = BASE_DIR / "processed_data.csv"


model = load_model(MODEL_FILE)

scalers = joblib.load(SCALER_FILE)

selected_stocks = joblib.load(STOCK_FILE)

features = joblib.load(FEATURE_FILE)


data = pd.read_csv(DATA_FILE)


data["Date"] = pd.to_datetime(
    data["Date"]
)


SEQUENCE_LENGTH = 60

close_index = features.index("Close")



# =====================================
# Load Frontend
# =====================================

@app.route("/")
def home():

    return send_file(
        BASE_DIR / "index.html"
    )



# =====================================
# Send Available Stocks
# =====================================

@app.route("/stocks")
def stocks():

    return jsonify(
        selected_stocks
    )



# =====================================
# Historical Stock Data
# =====================================

@app.route("/stock_data/<stock>")
def stock_data(stock):

    if stock not in selected_stocks:

        return jsonify(
            {
                "error":
                "Stock not found"
            }
        )


    stock_df = (
        data[
            data["Symbol"] == stock
        ]
        .sort_values("Date")
    )


    result = {

        "date":
        stock_df["Date"]
        .dt.strftime("%Y-%m-%d")
        .tolist(),

        "open":
        stock_df["Open"]
        .astype(float)
        .tolist(),

        "high":
        stock_df["High"]
        .astype(float)
        .tolist(),

        "low":
        stock_df["Low"]
        .astype(float)
        .tolist(),

        "close":
        stock_df["Close"]
        .astype(float)
        .tolist(),

        "volume":
        stock_df["Volume"]
        .astype(float)
        .tolist()

    }


    return jsonify(result)



# =====================================
# Historical Prediction Comparison
# =====================================

@app.route("/backtest/<stock>")
def backtest(stock):

    if stock not in selected_stocks:

        return jsonify(
            {
                "error":
                "Invalid stock selected"
            }
        ), 400


    stock_df = (
        data[
            data["Symbol"] == stock
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )


    if len(stock_df) <= SEQUENCE_LENGTH:

        return jsonify(
            {
                "error":
                "Insufficient historical data for comparison"
            }
        ), 400


    scaler = scalers[stock]

    scaled_data = scaler.transform(
        stock_df[features]
    )

    sequences = np.asarray(
        [
            scaled_data[
                index - SEQUENCE_LENGTH:index
            ]
            for index in range(
                SEQUENCE_LENGTH,
                len(stock_df)
            )
        ],
        dtype=np.float32
    )

    predictions_scaled = model.predict(
        sequences,
        batch_size=256,
        verbose=0
    ).reshape(-1)

    dummy = np.zeros(
        (
            len(predictions_scaled),
            len(features)
        )
    )

    dummy[:, close_index] = predictions_scaled

    predicted_prices = (
        scaler
        .inverse_transform(dummy)
        [:, close_index]
    )

    comparison_df = stock_df.iloc[SEQUENCE_LENGTH:]

    return jsonify(
        {
            "date":
                comparison_df["Date"]
                .dt.strftime("%Y-%m-%d")
                .tolist(),
            "actual":
                comparison_df["Close"]
                .astype(float)
                .tolist(),
            "predicted":
                predicted_prices
                .astype(float)
                .tolist()
        }
    )



# =====================================
# Prediction API
# =====================================

@app.route("/predict", methods=["POST"])
def predict():


    request_data = request.get_json()


    stock = request_data.get(
        "stock"
    )


    if stock not in selected_stocks:

        return jsonify(
            {
                "error":
                "Invalid stock selected"
            }
        ), 400



    stock_df = (
        data[
            data["Symbol"] == stock
        ]
        .sort_values("Date")
        .reset_index(drop=True)
    )



    if len(stock_df) < SEQUENCE_LENGTH:

        return jsonify(
            {
                "error":
                "Insufficient historical data"
            }
        ), 400



    scaler = scalers[stock]



    scaled_data = scaler.transform(
        stock_df[features]
    )



    last_60_days = scaled_data[
        -SEQUENCE_LENGTH:
    ]



    X_input = np.array(
        [
            last_60_days
        ]
    )



    prediction_scaled = model.predict(
        X_input,
        verbose=0
    )



    dummy = np.zeros(
        (
            1,
            len(features)
        )
    )


    dummy[0, close_index] = (
        prediction_scaled[0][0]
    )



    predicted_price = (
        scaler
        .inverse_transform(dummy)
        [0, close_index]
    )



    return jsonify(
        {
            "stock": stock,
            "predicted_price":
                round(
                    float(predicted_price),
                    2
                )
        }
    )



# =====================================
# Health Check
# =====================================

@app.route("/health")
def health():

    return jsonify(
        {
            "status":
            "API running"
        }
    )



# =====================================
# Run Application
# =====================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )




# from tensorflow.keras.models import load_model
# import joblib

# model = load_model("nepse_lstm_model.keras")
# scalers = joblib.load("scalers.pkl")
# selected_stocks = joblib.load("selected_stocks.pkl")
# features = joblib.load("features.pkl")



# from tensorflow.keras.models import load_model
# import joblib
# import pandas as pd

# model = load_model("nepse_lstm_model.keras")
# scalers = joblib.load("stock_scalers.pkl")
# data = pd.read_csv("stock_data.csv")

