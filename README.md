# Intraday Momentum ML Engine

A Streamlit dashboard that ingests 5-minute intraday market data via `yfinance`, engineers technical microstructure features (`RSI` and `VWAP` deviation), trains a Multi-Layer Perceptron (`MLPClassifier`) with leakage-safe chronological evaluation, and ranks tickers by predicted 15-minute upward momentum.

## Pipeline

```text
5m Market Data (yfinance, 5d, US/Eastern)
  -> Feature Engineering (14-bar RSI, 14-bar VWAP, VWAP Deviation)
  -> Per-Ticker Chronological 80/20 Split (with 3-bar / 15m embargo)
  -> scikit-learn Pipeline (StandardScaler + MLPClassifier [64, 32])
  -> Holdout Evaluation (Accuracy vs. Majority Baseline, ROC-AUC)
  -> Live Inference on Latest 5m Candle -> Top-3 Ranking & Plotly Candlestick Chart
```

## Key Features

- **Leakage-free time-series evaluation:** Splits each ticker chronologically (80% train / 20% test) with a 3-bar (`15m`) embargo gap so forward labels in the training window never overlap the test set.
- **Pipeline-isolated scaling:** Wraps `StandardScaler` and `MLPClassifier` in a `scikit-learn` `Pipeline` so feature scaling is fit strictly on training data.
- **Live candle scoring:** Retains the latest unlabeled 5-minute candles outside the training split so rankings reflect current market prices rather than delayed bars.
- **Transparent metrics:** Reports out-of-sample holdout Accuracy alongside the majority-class baseline, ROC-AUC, and train/test sample counts.
- **Interactive visualization:** Plots US Eastern-aligned 5-minute Plotly candlesticks with a dotted VWAP overlay and automatic after-hours/weekend rangebreaks.

## Demo

![Intraday Momentum Dashboard](assets/demo_dashboard.png)

## Tech Stack

- **UI & Visualization:** Streamlit, Plotly
- **Data & Technical Indicators:** `yfinance`, Pandas, NumPy, `ta`
- **Machine Learning:** Scikit-Learn (`Pipeline`, `StandardScaler`, `MLPClassifier`)

## Setup & Usage

1. Clone the repository and enter the directory:
   ```bash
   git clone [https://github.com/aryansinghiit06-cyber/Intraday-Momentum-ML-Engine.git](https://github.com/aryansinghiit06-cyber/Intraday-Momentum-ML-Engine.git)
   cd Intraday-Momentum-ML-Engine
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # On macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```