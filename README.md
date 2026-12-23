# NEPSE Insight

A Flask-based NEPSE stock dashboard that displays historical price data and uses a saved LSTM model to estimate the next closing price.

## Features

- Select a stock from the saved list.
- View historical closing prices and the latest recorded OHLC and volume data.
- See the change from the previous recorded close, historical returns, and the 52-week range.
- Generate an estimate for the next closing price.
- Compare historical actual closes with rolling model estimates. Each estimate uses the preceding 60 recorded sessions.

All displayed prices come from the included historical dataset or the saved model. This project does not fetch live market prices.

## Requirements

- Python 3.12 is recommended.
- Install the pinned packages from `requirements.txt`.
- Keep all model, scaler, feature, stock-list, and dataset files in the project directory.
- The charts use Chart.js from jsDelivr, so a browser needs internet access to load the chart library.

## Setup on Windows

Open PowerShell in the project directory and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000> in a browser. Stop the local server with **Ctrl+C** in the terminal.

The app loads the saved model and data files when it starts. The first startup may take a little while, particularly while TensorFlow initializes.

## Required project files

| File | Purpose |
| --- | --- |
| `app.py` | Flask server, API routes, and model inference |
| `index.html` | Dashboard interface and charts |
| `requirements.txt` | Pinned Python dependencies |
| `nepse_lstm_model.keras` | Saved LSTM model |
| `scalers.pkl` | Per-stock feature scalers |
| `features.pkl` | Feature names and input order |
| `selected_stocks.pkl` | Stocks available in the dashboard |
| `processed_data.csv` | Historical stock records |

The CSV is expected to contain `Symbol`, `Date`, `Open`, `High`, `Low`, `Close`, and `Volume` columns. The model and scaler artifacts must match the feature order and stock symbols used by the app.

## API

| Method and route | Description |
| --- | --- |
| `GET /` | Serves the dashboard |
| `GET /health` | Returns API status |
| `GET /stocks` | Returns the available stock symbols |
| `GET /stock_data/<stock>` | Returns historical dates and OHLCV arrays |
| `GET /backtest/<stock>` | Returns actual and rolling predicted closes for historical dates |
| `POST /predict` | Estimates the next close; send JSON such as `{"stock":"CHCL"}` |

The `/backtest/<stock>` route starts producing estimates after the first 60 records, using each preceding 60-record window to predict the next recorded close. Those estimates are computed when requested; they are not saved in the model file.

## Notes and limitations

- The historical actual-versus-predicted chart is a retrospective comparison, not necessarily an out-of-sample evaluation. Use a properly held-out dataset to assess predictive performance.
- Model outputs are estimates, not guaranteed prices or investment advice.
- `app.py` runs Flask's development server with debug mode enabled. Use a production WSGI server and appropriate security configuration before deploying beyond local development.
