from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st
from ta.momentum import RSIIndicator
from ta.volume import VolumeWeightedAveragePrice
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(
    layout="wide",
    page_title="Intraday Momentum ML Engine",
    page_icon="⚡",
)

TICKERS = ["AAPL", "MSFT", "TSLA", "NVDA", "GOOGL", "META", "AMZN", "NFLX", "AMD", "INTC"]
FEATURES = ["RSI", "VWAP_Dev"]
HORIZON_BARS = 3  # 15min forward prediction horizon
INDICATOR_WINDOW = 14
TRAIN_RATIO = 0.8

st.markdown(
    """
<style>
    .stApp {
        background-color: #0E1117;
    }

    div[data-testid="metric-container"] {
        background-color: #1E1E2F;
        border: 1px solid #33334D;
        padding: 5% 5% 5% 10%;
        border-radius: 12px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease-in-out;
    }

    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
        border-color: #4CAF50;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: -webkit-linear-gradient(#4CAF50, #2E7D32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }

    .sub-title {
        color: #8888A0;
        font-size: 1.05rem;
        margin-bottom: 24px;
        font-weight: 400;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">Intraday Momentum Engine</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">MLP-based 15-minute momentum ranking using 5m RSI & VWAP microstructure features</p>',
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300)
def fetch_and_process_data() -> pd.DataFrame:
    all_data: list[pd.DataFrame] = []

    for ticker in TICKERS:
        try:
            df = yf.download(ticker, period="5d", interval="5m", progress=False)
            if df.empty or len(df) < 50:
                continue

            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = df.loc[:, ~df.columns.duplicated()].copy()

            # Convert index to NYSE/NASDAQ hours so Plotly rangebreaks align accurately
            if df.index.tz is not None:
                df.index = df.index.tz_convert("America/New_York").tz_localize(None)

            df = df.sort_index().ffill()

            df["RSI"] = RSIIndicator(close=df["Close"], window=INDICATOR_WINDOW).rsi()
            df["VWAP"] = VolumeWeightedAveragePrice(
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                volume=df["Volume"],
                window=INDICATOR_WINDOW,
            ).volume_weighted_average_price()

            safe_vwap = df["VWAP"].replace(0, np.nan)
            df["VWAP_Dev"] = (df["Close"] - safe_vwap) / safe_vwap
            df.replace([np.inf, -np.inf], np.nan, inplace=True)

            # Drop warmup rows with missing features
            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"] + FEATURES)
            if len(df) < 30:
                continue

            # Forward target stays NaN on the latest HORIZON_BARS candles (used for live inference, not training)
            df["Future_Close"] = df["Close"].shift(-HORIZON_BARS)
            df["Target_Up"] = np.where(
                df["Future_Close"].notna(),
                (df["Future_Close"] > df["Close"]).astype(int),
                np.nan,
            )

            df["Ticker"] = ticker
            all_data.append(df)
        except Exception:
            continue

    return pd.concat(all_data) if all_data else pd.DataFrame()


def train_and_predict(
    df: pd.DataFrame,
) -> tuple[list[tuple[str, float]], dict[str, float | int | None], pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    # Per-ticker chronological split with a HORIZON_BARS embargo to prevent lookahead leakage
    for _, ticker_df in df.groupby("Ticker", sort=False):
        labeled = ticker_df.dropna(subset=FEATURES + ["Target_Up"]).sort_index()
        if len(labeled) < 20:
            continue

        split_idx = int(len(labeled) * TRAIN_RATIO)
        train_end = max(0, split_idx - HORIZON_BARS)
        if train_end > 0 and split_idx < len(labeled):
            train_parts.append(labeled.iloc[:train_end])
            test_parts.append(labeled.iloc[split_idx:])

    if not train_parts or not test_parts:
        raise ValueError("Not enough historical bars to build a chronological train/test split.")

    train_df = pd.concat(train_parts)
    test_df = pd.concat(test_parts)

    X_train = train_df[FEATURES]
    y_train = train_df["Target_Up"].astype(int)
    X_test = test_df[FEATURES]
    y_test = test_df["Target_Up"].astype(int)

    if y_train.nunique() < 2:
        raise ValueError("Training data contains only a single class; cannot train classifier.")

    # Pipeline guarantees StandardScaler is fit strictly on training data
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    max_iter=500,
                    early_stopping=len(X_train) >= 100,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= 0.5).astype(int)
    test_acc = float(accuracy_score(y_test, test_preds))
    baseline_acc = float(max(y_test.mean(), 1.0 - y_test.mean()))
    test_auc = float(roc_auc_score(y_test, test_probs)) if y_test.nunique() > 1 else None

    # Score the actual latest candle per ticker
    latest_probs: dict[str, float] = {}
    for ticker, ticker_df in df.groupby("Ticker", sort=False):
        latest_row = ticker_df.sort_index().iloc[-1:][FEATURES]
        latest_probs[str(ticker)] = float(model.predict_proba(latest_row)[0][1])

    ranked_stocks = sorted(latest_probs.items(), key=lambda item: item[1], reverse=True)
    metrics: dict[str, float | int | None] = {
        "test_acc": test_acc,
        "baseline_acc": baseline_acc,
        "test_auc": test_auc,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
    }
    return ranked_stocks, metrics, df


if st.button("Run Intraday Momentum Scan", type="primary", use_container_width=True):
    with st.spinner("Fetching 5-minute market data and training MLP classifier..."):
        data = fetch_and_process_data()

        if data.empty:
            st.error(
                "Market data unavailable. Please check your internet connection or try again later."
            )
        else:
            try:
                ranked_stocks, metrics, full_data = train_and_predict(data)
                st.session_state["ranked_stocks"] = ranked_stocks
                st.session_state["metrics"] = metrics
                st.session_state["full_data"] = full_data
            except ValueError as exc:
                st.error(str(exc))


if "ranked_stocks" in st.session_state and "full_data" in st.session_state:
    ranked_stocks = st.session_state["ranked_stocks"]
    metrics = st.session_state["metrics"]
    full_data = st.session_state["full_data"]

    st.subheader("Top 3 Intraday Focus Stocks")
    st.caption(
        "Predicted probability of upward price movement over the next 15 minutes (latest 5m candle)."
    )

    cols = st.columns(3)
    for col, (ticker, prob) in zip(cols, ranked_stocks[:3]):
        ticker_df = full_data[full_data["Ticker"] == ticker].sort_index()
        current_price = float(ticker_df["Close"].iloc[-1])
        with col:
            st.metric(
                label=ticker,
                value=f"${current_price:.2f}",
                delta=f"{prob * 100:.1f}% Bullish Probability",
            )

    auc_text = f"{metrics['test_auc']:.3f}" if metrics["test_auc"] is not None else "N/A"
    st.caption(
        f"Chronological 80/20 Holdout — Accuracy: **{metrics['test_acc'] * 100:.1f}%** "
        f"(Majority Baseline: {metrics['baseline_acc'] * 100:.1f}%) | "
        f"ROC-AUC: **{auc_text}** | "
        f"Samples: {metrics['train_samples']} train / {metrics['test_samples']} test"
    )

    st.divider()
    st.subheader("Intraday Order Flow & VWAP Visualization")

    available_tickers = [ticker for ticker, _ in ranked_stocks]
    selected_ticker = st.selectbox("Analyze Specific Asset:", available_tickers, index=0)
    chart_df = full_data[full_data["Ticker"] == selected_ticker].sort_index().tail(100)

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=chart_df.index,
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="Price Action",
            increasing_line_color="#26A69A",
            decreasing_line_color="#EF5350",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=chart_df.index,
            y=chart_df["VWAP"],
            line=dict(color="#FFA726", width=2, dash="dot"),
            name="VWAP",
        )
    )

    fig.update_xaxes(
        rangebreaks=[
            dict(bounds=[16, 9.5], pattern="hour"),
            dict(bounds=["sat", "mon"]),
        ]
    )

    fig.update_layout(
        title=dict(
            text=f"{selected_ticker} Intraday Microstructure (5m, ET)",
            font=dict(size=20, color="#FFFFFF"),
        ),
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=600,
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        margin=dict(l=20, r=20, t=60, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    st.plotly_chart(fig, use_container_width=True)