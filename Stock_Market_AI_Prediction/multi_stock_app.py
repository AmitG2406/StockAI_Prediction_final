
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

# ======================================================
# 1. APPLICATION CONFIGURATION
# ======================================================

st.set_page_config(
    page_title="StockAI - Multi Stock Prediction",
    page_icon="📈",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models/decision_tree_model.joblib"

METADATA_PATH = BASE_DIR / "models/model_metadata.json"

CLASS_ORDER = ["BUY", "HOLD", "SELL"]

COLORS = {
    "BUY": "#22c55e",
    "HOLD": "#eab308",
    "SELL": "#ef4444"
}

# ======================================================
# 2. LOAD EXISTING TRAINED MODEL
# ======================================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


try:

    model, metadata = load_model()

    feature_columns = list(model.feature_names_in_)

    if feature_columns != metadata["feature_columns"]:
        raise ValueError("Model feature mismatch.")

except Exception as e:

    st.error(f"Unable to load model: {e}")

    st.stop()

# ======================================================
# 3. AUTOMATIC DATA PREPROCESSING
# ======================================================

def preprocess_data(uploaded_file):

    df = pd.read_csv(uploaded_file)

    original_records = len(df)

    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    column_mapping = {
        "open_price": "open",
        "high_price": "high",
        "low_price": "low",
        "close_price": "close",
        "last_price": "last",
        "average_price": "average",
        "total_traded_quantity": "volume",
        "no._of_trades": "trades",
        "turnover_₹": "turnover"
    }

    df = df.rename(columns=column_mapping)

    required_columns = [
        "symbol", "series", "date",
        "open", "high", "low", "close"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["symbol"] = (
        df["symbol"].astype("string")
        .str.strip().str.upper()
    )

    df["series"] = (
        df["series"].astype("string")
        .str.strip().str.upper()
    )

    df = df[df["series"] == "EQ"].copy()

    if df.empty:
        raise ValueError("No EQ records found.")

    if (
        df["symbol"].isna().any()
        or df["symbol"].eq("").any()
        or df["symbol"].nunique() != 1
    ):
        raise ValueError(
            "Upload data for exactly one stock."
        )

    stock_symbol = str(df["symbol"].iloc[0])

    df["date"] = pd.to_datetime(
        df["date"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    numeric_columns = [
        "open", "high", "low", "close",
        "volume", "last", "average",
        "prev_close", "trades", "turnover"
    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(
                df[col].astype(str)
                .str.replace(",", "", regex=False)
                .str.strip(),
                errors="coerce"
            )

    df = (
        df.drop_duplicates()
        .sort_values("date")
        .reset_index(drop=True)
    )

    if df[required_columns].isna().any().any():
        raise ValueError("Missing or invalid required values.")

    if df["date"].duplicated().any():
        raise ValueError("Duplicate trading dates detected.")

    if len(df) < 50:
        raise ValueError(
            "Minimum 50 trading records required."
        )

    prices = df[["open", "high", "low", "close"]]

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Non-finite prices detected.")

    if (prices <= 0).any().any():
        raise ValueError("Invalid stock prices detected.")

    valid_ohlc = (
        (df["high"] >= df["low"]) &
        (df["high"] >= df["open"]) &
        (df["high"] >= df["close"]) &
        (df["low"] <= df["open"]) &
        (df["low"] <= df["close"])
    )

    if not valid_ohlc.all():
        raise ValueError("Invalid OHLC relationships.")

    return df, stock_symbol, original_records

# ======================================================
# 4. CORPORATE ACTION ADJUSTMENT
# ======================================================

def adjust_prices(df, actions):

    df = df.copy()

    df["adjusted_close"] = df["close"].astype(float)

    for effective_date, factor in sorted(actions):

        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("Invalid adjustment factor.")

        effective_date = pd.Timestamp(effective_date)

        mask = df["date"] >= effective_date

        df.loc[mask, "adjusted_close"] *= factor

    prices = df["adjusted_close"]

    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid adjusted prices.")

    return df

# ======================================================
# 5. AUTOMATIC FEATURE EXTRACTION
# ======================================================

def extract_features(df):

    df = df.copy()

    price = df["adjusted_close"]

    # Moving averages

    df["SMA_20"] = price.rolling(20).mean()

    df["SMA_50"] = price.rolling(50).mean()

    # Daily return

    df["Daily_Return"] = price.pct_change() * 100

    # RSI using Wilder's smoothing

    period = 14

    delta = price.diff()

    gains = delta.clip(lower=0)

    losses = -delta.clip(upper=0)

    avg_gain = pd.Series(
        np.nan, index=df.index, dtype=float
    )

    avg_loss = pd.Series(
        np.nan, index=df.index, dtype=float
    )

    avg_gain.iloc[period] = (
        gains.iloc[1:period + 1].mean()
    )

    avg_loss.iloc[period] = (
        losses.iloc[1:period + 1].mean()
    )

    for i in range(period + 1, len(df)):

        avg_gain.iloc[i] = (
            avg_gain.iloc[i - 1] * (period - 1)
            + gains.iloc[i]
        ) / period

        avg_loss.iloc[i] = (
            avg_loss.iloc[i - 1] * (period - 1)
            + losses.iloc[i]
        ) / period

    rs = avg_gain / avg_loss

    df["RSI_14"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI_14"
    ] = 100

    df.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI_14"
    ] = 0

    df.loc[
        (avg_gain == 0) & (avg_loss == 0),
        "RSI_14"
    ] = 50

    # Relative price features

    df["Price_to_SMA_20"] = (
        price / df["SMA_20"] - 1
    ) * 100

    df["Price_to_SMA_50"] = (
        price / df["SMA_50"] - 1
    ) * 100

    features = (
        df.dropna(subset=feature_columns)
        .reset_index(drop=True)
    )

    if features.empty:
        raise ValueError("No usable feature records.")

    if len(features) != len(df) - 49:
        raise ValueError("Unexpected missing feature records.")

    if not np.isfinite(
        features[feature_columns].to_numpy()
    ).all():
        raise ValueError("Invalid feature values.")

    if features["date"].iloc[-1] != df["date"].iloc[-1]:
        raise ValueError("Latest trading record was lost.")

    return features

# ======================================================
# 6. AI PREDICTION FUNCTION
# ======================================================

def generate_prediction(features):

    latest = features.tail(1)

    model_input = latest[feature_columns]

    prediction = str(model.predict(model_input)[0])

    probabilities = model.predict_proba(model_input)[0]

    probability_dict = dict(
        zip(model.classes_, probabilities)
    )

    score = float(probability_dict[prediction])

    return prediction, score, probability_dict

# ======================================================
# 7. DASHBOARD HEADER
# ======================================================

st.title("📈 StockAI Analytics")

st.subheader("Multi-Stock AI Recommendation System")

st.caption(
    "Upload historical NSE stock data to generate "
    "AI-based trading recommendations."
)

st.divider()

# ======================================================
# 8. SIDEBAR
# ======================================================

with st.sidebar:

    st.header("Model Information")

    st.write("**Algorithm:** Decision Tree")

    st.write(
        "**Training Stock:**",
        metadata["stock_symbol"]
    )

    st.write("**Input Features:** 6")

    st.write("**Exchange:** NSE")

    st.write("**Prediction Horizon:** Next trading session")

    
    st.metric("Target Model Accuracy", "74.00%")

    st.divider()

    st.info(
        "Educational prototype. "
        "Cross-stock predictive accuracy is not established."
    )

# ======================================================
# 9. CSV UPLOAD
# ======================================================

uploaded_file = st.file_uploader(
    "Upload historical NSE stock dataset",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Upload an NSE historical equity CSV file "
        "containing at least 50 trading sessions."
    )

    st.stop()

try:

    df, stock_symbol, original_records = (
        preprocess_data(uploaded_file)
    )

except Exception as e:

    st.error(f"Data preprocessing failed: {e}")

    st.stop()

st.success(f"{stock_symbol} dataset loaded successfully.")

# ======================================================
# 10. DATASET OVERVIEW
# ======================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric("Stock", stock_symbol)

col2.metric("Original Records", original_records)

col3.metric("Cleaned Records", len(df))

col4.metric(
    "Latest Close",
    f"₹{df['close'].iloc[-1]:,.2f}"
)

st.caption(
    f"Dataset period: "
    f"{df['date'].min():%d %b %Y} to "
    f"{df['date'].max():%d %b %Y}"
)

with st.expander("View Cleaned Dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )

# ======================================================
# 11. CORPORATE ACTION VERIFICATION
# ======================================================

st.subheader("Corporate Action Verification")

raw_returns = df["close"].pct_change() * 100

unusual = df.loc[
    raw_returns.abs() >= 20,
    ["date", "close"]
].copy()

unusual["Return_Percent"] = raw_returns.loc[
    unusual.index
]

if not unusual.empty:

    st.warning(
        "Large price movements detected. "
        "Check for stock splits or bonus issues."
    )

    st.dataframe(unusual, use_container_width=True)

else:

    st.info(
        "No daily price movements of 20% or more detected. "
        "This does not rule out corporate actions."
    )

action_type = st.radio(
    "Corporate action status",
    [
        "No adjustment required",
        "Enter stock split or bonus adjustments"
    ]
)

actions = []

if action_type == "Enter stock split or bonus adjustments":

    action_count = st.number_input(
        "Number of corporate actions",
        min_value=1,
        max_value=20,
        value=1,
        step=1
    )

    for i in range(int(action_count)):

        c1, c2 = st.columns(2)

        effective_date = c1.date_input(
            f"Effective date {i + 1}",
            value=df["date"].iloc[-1].date(),
            min_value=df["date"].iloc[0].date(),
            max_value=df["date"].iloc[-1].date(),
            key=f"date_{i}"
        )

        factor = c2.number_input(
            f"Adjustment factor {i + 1}",
            min_value=0.01,
            value=2.0,
            step=0.1,
            key=f"factor_{i}"
        )

        actions.append(
            (str(effective_date), float(factor))
        )

    st.caption(
        "Example: a 1:1 bonus issue or a 2-for-1 "
        "stock split uses a forward adjustment factor of 2."
    )

verified = st.checkbox(
    "I have verified corporate actions for this "
    "stock and dataset period."
)

# ======================================================
# 12. GENERATE RECOMMENDATION
# ======================================================

st.divider()

if not verified:

    st.warning(
        "Verify corporate actions before generating "
        "a recommendation."
    )

    st.stop()

try:

    adjusted_df = adjust_prices(df, actions)

    features = extract_features(adjusted_df)

except Exception as e:

    st.error(f"Feature extraction failed: {e}")

    st.stop()

st.success(
    f"All six technical features calculated. "
    f"{len(features)} usable records available."
)

# Use a toggle so results remain visible during downloads.

show_prediction = st.toggle(
    "Generate AI Recommendation",
    value=False
)

if not show_prediction:
    st.stop()

try:

    prediction, score, probabilities = (
        generate_prediction(features)
    )

except Exception as e:

    st.error(f"Prediction failed: {e}")

    st.stop()

latest = features.iloc[-1]

# ======================================================
# 13. RECOMMENDATION CARD
# ======================================================

st.header(f"{stock_symbol} — AI Recommendation")

color = COLORS[prediction]

html = f"""
<div style="background-color:{color}15;
border:2px solid {color};
border-radius:15px;
padding:25px;
text-align:center;">
<p style="font-size:18px;">AI Recommendation</p>
<h1 style="color:{color};font-size:55px;margin:5px;">
{prediction}
</h1>
<h2 style="margin:5px;">{score:.2%}</h2>
<p>Estimated Model Score</p>
</div>
"""

st.markdown(html, unsafe_allow_html=True)

messages = {
    "BUY": "Model predicts a next-session gain of at least 1%.",
    "HOLD": "Model predicts a return strictly between -1% and +1%.",
    "SELL": "Model predicts a next-session loss of at least 1%."
}

st.write(messages[prediction])

st.caption(
    f"Based on trading data dated "
    f"{latest['date']:%d %b %Y}."
)

# ======================================================
# 14. CLASS PROBABILITY CHART
# ======================================================

probability_df = pd.DataFrame({

    "Recommendation": CLASS_ORDER,

    "Probability": [
        probabilities[label] * 100
        for label in CLASS_ORDER
    ]
})

fig = px.bar(
    probability_df,
    x="Recommendation",
    y="Probability",
    color="Recommendation",
    color_discrete_map=COLORS,
    text_auto=".2f",
    title="AI Recommendation Probabilities"
)

fig.update_layout(
    template="plotly_dark",
    showlegend=False,
    yaxis_range=[0, 110],
    yaxis_title="Estimated Probability (%)"
)

st.plotly_chart(fig, use_container_width=True)

# ======================================================
# 15. TECHNICAL INDICATORS
# ======================================================

st.subheader("Latest Technical Indicators")

c1, c2, c3 = st.columns(3)

c1.metric("SMA 20", f"{latest['SMA_20']:,.2f}")

c2.metric("SMA 50", f"{latest['SMA_50']:,.2f}")

c3.metric("RSI 14", f"{latest['RSI_14']:.2f}")

c4, c5, c6 = st.columns(3)

c4.metric(
    "Daily Return",
    f"{latest['Daily_Return']:.2f}%"
)

c5.metric(
    "Price to SMA 20",
    f"{latest['Price_to_SMA_20']:.2f}%"
)

c6.metric(
    "Price to SMA 50",
    f"{latest['Price_to_SMA_50']:.2f}%"
)

# ======================================================
# 16. HISTORICAL PRICE CHART
# ======================================================

st.subheader("Historical Price and Moving Averages")

chart_data = features.tail(250)

price_fig = go.Figure()

for column, name, line_color in [

    ("adjusted_close", "Adjusted Close", "#38bdf8"),

    ("SMA_20", "SMA 20", "#22c55e"),

    ("SMA_50", "SMA 50", "#f59e0b")
]:

    price_fig.add_trace(
        go.Scatter(
            x=chart_data["date"],
            y=chart_data[column],
            name=name,
            line=dict(color=line_color)
        )
    )

price_fig.update_layout(
    template="plotly_dark",
    xaxis_title="Trading Date",
    yaxis_title="Adjusted Price",
    height=450
)

st.plotly_chart(
    price_fig,
    use_container_width=True
)

# ======================================================
# 17. DOWNLOADABLE PREDICTION REPORT
# ======================================================

report = {

    "Stock": stock_symbol,

    "Training_Stock": metadata["stock_symbol"],

    "Trading_Date": latest["date"].strftime("%Y-%m-%d"),

    "Closing_Price": float(latest["close"]),

    "Recommendation": prediction,

    "Model_Score": score,

    "Probability_BUY": float(probabilities["BUY"]),

    "Probability_HOLD": float(probabilities["HOLD"]),

    "Probability_SELL": float(probabilities["SELL"]),

    "Prediction_Horizon": "Next trading session",

    "Cross_Stock_Validation": "Not established",

    "Purpose": "Educational prototype"
}

for feature in feature_columns:

    report[feature] = float(latest[feature])

report_df = pd.DataFrame([report])

st.subheader("Download Reports")

d1, d2 = st.columns(2)

d1.download_button(
    label="Download AI Recommendation",
    data=report_df.to_csv(index=False),
    file_name=f"{stock_symbol}_recommendation.csv",
    mime="text/csv"
)

d2.download_button(
    label="Download Extracted Features",
    data=features.to_csv(index=False),
    file_name=f"{stock_symbol}_feature_data.csv",
    mime="text/csv"
)

with st.expander("View Extracted Feature Dataset"):

    st.dataframe(
        features,
        use_container_width=True
    )

# ======================================================
# 18. DISCLAIMER AND FOOTER
# ======================================================

st.divider()

st.warning(
    "This model was trained on RELIANCE historical data. "
    "Its accuracy for other stocks is unverified. "
    "Model scores are not calibrated confidence values. "
    "This application is intended for educational use."
)

st.caption(
    "StockAI Analytics | Artificial Intelligence Mini Project"
)
