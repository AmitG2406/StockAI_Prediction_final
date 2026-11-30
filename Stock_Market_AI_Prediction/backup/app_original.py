
# ============================================================
# STEP 12: STREAMLIT DASHBOARD
# AI-Based Stock Market Trading Recommendation System
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import json

from pathlib import Path
from plotly.subplots import make_subplots


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="StockAI Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

COLORS = {
    "BUY": "#22c55e",
    "HOLD": "#eab308",
    "SELL": "#ef4444"
}


# ============================================================
# 2. CUSTOM DASHBOARD STYLING
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #f8fafc;
}

h1, h2, h3 {
    color: #f1f5f9;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD SAVED MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load(
        MODEL_DIR / "decision_tree_model.joblib"
    )

    with open(
        MODEL_DIR / "model_metadata.json",
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return model, metadata


@st.cache_data
def load_datasets():

    historical = pd.read_csv(
        DATA_DIR / "indicator_data.csv",
        parse_dates=["date"]
    ).sort_values("date")

    features = pd.read_csv(
        DATA_DIR / "feature_data.csv",
        parse_dates=["date"]
    ).sort_values("date")

    predictions = pd.read_csv(
        OUTPUT_DIR / "test_predictions.csv",
        parse_dates=[
            "date",
            "Next_Trading_Date"
        ]
    ).sort_values("date")

    comparison = pd.read_csv(
        OUTPUT_DIR / "test_model_comparison.csv"
    )

    importance = pd.read_csv(
        OUTPUT_DIR / "feature_importance.csv"
    )

    report = pd.read_csv(
        OUTPUT_DIR / "classification_report.csv",
        index_col=0
    )

    return (
        historical,
        features,
        predictions,
        comparison,
        importance,
        report
    )


try:

    model, metadata = load_model()

    (
        historical,
        features,
        predictions,
        comparison,
        importance,
        report
    ) = load_datasets()

    feature_columns = metadata["feature_columns"]

    if list(model.feature_names_in_) != feature_columns:

        raise ValueError(
            "Model and metadata feature order mismatch."
        )

    if historical.empty or features.empty:

        raise ValueError(
            "Required datasets are empty."
        )

    latest_record = features.tail(1)

    latest_features = latest_record[
        feature_columns
    ].copy()

    if not np.isfinite(
        latest_features.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Latest record contains invalid features."
        )

except Exception as error:

    st.error(
        "Unable to load project files."
    )

    st.exception(error)

    st.stop()


# ============================================================
# 4. REUSABLE FUNCTIONS
# ============================================================

def predict_stock(input_features):

    prediction = str(
        model.predict(input_features)[0]
    )

    probabilities = model.predict_proba(
        input_features
    )[0]

    probability_dict = {

        str(label): float(probability)

        for label, probability in zip(
            model.classes_,
            probabilities
        )
    }

    score = probability_dict[prediction]

    return prediction, score, probability_dict


def style_chart(fig, height=450):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        font=dict(color="#e2e8f0"),
        height=height,
        margin=dict(
            l=25,
            r=25,
            t=55,
            b=25
        ),
        legend=dict(
            orientation="h",
            y=1.02,
            x=0
        )
    )

    fig.update_xaxes(
        gridcolor="#253247"
    )

    fig.update_yaxes(
        gridcolor="#253247"
    )

    return fig



def recommendation_card(prediction, score):

    colors = {
        "BUY": "#22c55e",
        "HOLD": "#eab308",
        "SELL": "#ef4444"
    }

    color = colors.get(prediction, "#94a3b8")

    html = f"""
<div style="background-color:#172033;
            border:2px solid {color};
            border-radius:15px;
            padding:25px;
            text-align:center;">

<p style="color:#94a3b8;font-size:15px;">
AI GENERATED RECOMMENDATION
</p>

<h1 style="color:{color};font-size:48px;margin:5px;">
{prediction}
</h1>

<h2 style="color:#f8fafc;margin:10px;">
{score:.2%}
</h2>

<p style="color:#94a3b8;font-size:14px;">
Estimated Model Score
</p>

</div>
"""

    st.markdown(html, unsafe_allow_html=True)



def probability_chart(probabilities):

    labels = ["BUY", "HOLD", "SELL"]

    values = [
        probabilities[label] * 100
        for label in labels
    ]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[
                COLORS[label]
                for label in labels
            ],
            text=[
                f"{value:.2f}%"
                for value in values
            ],
            textposition="outside"
        )
    )

    fig.update_layout(
        title="Estimated Class Probabilities",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 110]
    )

    return style_chart(fig, 350)


def price_chart(data):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["adjusted_close"],
            name="Adjusted Close",
            line=dict(
                color="#38bdf8",
                width=2
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["SMA_20"],
            name="SMA 20",
            line=dict(
                color="#f59e0b",
                width=1.5
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["SMA_50"],
            name="SMA 50",
            line=dict(
                color="#22c55e",
                width=1.5
            )
        )
    )

    fig.update_layout(
        title="Stock Price and Moving Averages",
        yaxis_title="Forward-Adjusted Price Scale",
        hovermode="x unified"
    )

    return style_chart(fig)


# ============================================================
# 5. LATEST STOCK PREDICTION
# ============================================================

latest_prediction, latest_score, latest_probs = (
    predict_stock(latest_features)
)

latest_date = latest_record["date"].iloc[0]

latest_close = float(
    latest_record["close"].iloc[0]
)

latest_return = float(
    latest_record["Daily_Return"].iloc[0]
)

metrics = metadata["test_metrics"]

baseline_metrics = metadata[
    "baseline_test_metrics"
]


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📈 StockAI Analytics")

st.sidebar.caption(
    "AI-Powered Stock Market Analysis"
)

st.sidebar.divider()

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard Overview",
        "Technical Analysis",
        "AI Prediction",
        "Historical Signals",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Stock Information")

st.sidebar.write("**Stock:** RELIANCE")
st.sidebar.write("**Exchange:** NSE")
st.sidebar.write("**Series:** EQ")

st.sidebar.write(
    "**Data as of:** "
    + latest_date.strftime("%d %B %Y")
)

st.sidebar.write(
    "**Algorithm:** Decision Tree"
)

st.sidebar.divider()

st.sidebar.caption(
    "Fundamentals of Artificial Intelligence"
)

st.sidebar.caption(
    "B.Tech Information Technology"
)

st.sidebar.warning(
    "Educational prototype. "
    "Not intended for actual trading decisions."
)


# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.title("📊 Stock Market Dashboard")

    st.caption(
        "RELIANCE | National Stock Exchange | "
        "Historical Market Analysis"
    )

    st.info(
        "Latest available historical data: "
        + latest_date.strftime("%d %B %Y")
        + " — not a live market feed."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Closing Price",
        f"₹{latest_close:,.2f}",
        f"{latest_return:+.2f}%"
    )

    c2.metric(
        "AI Recommendation",
        latest_prediction
    )

    c3.metric(
        "Model Score",
        f"{latest_score * 100:.2f}%"
    )

    c4.metric(
        "Test Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

    st.divider()

    left, right = st.columns([2, 1])

    with left:

        st.plotly_chart(
            price_chart(
                historical.tail(250)
            ),
            use_container_width=True
        )

    with right:

        recommendation_card(
            latest_prediction,
            latest_score
        )

        st.plotly_chart(
            probability_chart(latest_probs),
            use_container_width=True
        )

    st.subheader("Latest Technical Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "SMA 20 (Adjusted)",
        f"{latest_record['SMA_20'].iloc[0]:,.2f}"
    )

    c2.metric(
        "SMA 50 (Adjusted)",
        f"{latest_record['SMA_50'].iloc[0]:,.2f}"
    )

    c3.metric(
        "RSI 14",
        f"{latest_record['RSI_14'].iloc[0]:.2f}"
    )

    c4.metric(
        "Daily Return",
        f"{latest_return:+.2f}%"
    )

    st.caption(
        "SMA values use the forward-adjusted "
        "price scale, not the actual quoted price."
    )

    st.subheader("Recent Stock Market Records")

    recent_columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "RSI_14",
        "Daily_Return"
    ]

    st.dataframe(
        historical[recent_columns]
        .tail(10)
        .sort_values(
            "date",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 8. TECHNICAL ANALYSIS
# ============================================================

elif page == "Technical Analysis":

    st.title("📉 Technical Analysis")

    st.caption(
        "Explore historical prices and indicators."
    )

    period = st.selectbox(
        "Select Trading Period",
        [
            "Last 30 Sessions",
            "Last 90 Sessions",
            "Last 180 Sessions",
            "Last 250 Sessions",
            "Complete Dataset"
        ],
        index=3
    )

    period_map = {
        "Last 30 Sessions": 30,
        "Last 90 Sessions": 90,
        "Last 180 Sessions": 180,
        "Last 250 Sessions": 250
    }

    if period == "Complete Dataset":

        filtered = historical.copy()

    else:

        filtered = historical.tail(
            period_map[period]
        ).copy()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Price & SMA",
        "RSI",
        "Daily Returns",
        "Volume"
    ])

    with tab1:

        st.plotly_chart(
            price_chart(filtered),
            use_container_width=True
        )

        st.caption(
            "Forward-adjusted prices maintain "
            "continuity across the 1:1 bonus issue."
        )

        st.subheader("Actual OHLC Candlestick Chart")

        candle = go.Figure(
            go.Candlestick(
                x=filtered["date"],
                open=filtered["open"],
                high=filtered["high"],
                low=filtered["low"],
                close=filtered["close"],
                name="RELIANCE"
            )
        )

        candle.update_layout(
            title="Historical Candlestick Chart",
            yaxis_title="Actual Price (INR)",
            xaxis_rangeslider_visible=False
        )

        st.plotly_chart(
            style_chart(candle),
            use_container_width=True
        )

        st.caption(
            "Actual prices are unadjusted and may "
            "show discontinuities at corporate actions."
        )

    with tab2:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=filtered["date"],
                y=filtered["RSI_14"],
                name="RSI 14",
                line=dict(
                    color="#a78bfa",
                    width=2
                )
            )
        )

        fig.add_hline(
            y=70,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text="Overbought"
        )

        fig.add_hline(
            y=30,
            line_dash="dash",
            line_color="#22c55e",
            annotation_text="Oversold"
        )

        fig.add_hrect(
            y0=70,
            y1=100,
            fillcolor="#ef4444",
            opacity=0.08,
            line_width=0
        )

        fig.add_hrect(
            y0=0,
            y1=30,
            fillcolor="#22c55e",
            opacity=0.08,
            line_width=0
        )

        fig.update_layout(
            title="Relative Strength Index",
            yaxis_range=[0, 100]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.caption(
            "RSI thresholds describe conventional "
            "momentum zones, not guaranteed signals."
        )

    with tab3:

        fig = go.Figure(
            go.Bar(
                x=filtered["date"],
                y=filtered["Daily_Return"],
                marker_color=np.where(
                    filtered["Daily_Return"] >= 0,
                    "#22c55e",
                    "#ef4444"
                )
            )
        )

        fig.update_layout(
            title="Daily Stock Returns",
            yaxis_title="Return (%)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        returns = filtered[
            "Daily_Return"
        ].dropna()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Return",
            f"{returns.mean():.2f}%"
        )

        c2.metric(
            "Maximum Return",
            f"{returns.max():.2f}%"
        )

        c3.metric(
            "Minimum Return",
            f"{returns.min():.2f}%"
        )

    with tab4:

        fig = go.Figure(
            go.Bar(
                x=filtered["date"],
                y=filtered["volume"],
                marker_color="#14b8a6"
            )
        )

        fig.update_layout(
            title="Historical Trading Volume",
            yaxis_title="Traded Shares"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )


# ============================================================
# 9. AI PREDICTION MODULE
# ============================================================

elif page == "AI Prediction":

    st.title("🤖 AI Trading Recommendation")

    st.caption(
        "Generate predictions using the saved "
        "Decision Tree Classifier."
    )

    prediction_mode = st.radio(
        "Select Prediction Mode",
        [
            "Latest Available Market Record",
            "Custom Technical Indicators"
        ]
    )

    if prediction_mode == (
        "Latest Available Market Record"
    ):

        input_features = latest_features.copy()

        st.write(
            "**Trading Date:**",
            latest_date.strftime("%d %B %Y")
        )

        st.write(
            "**Closing Price:**",
            f"₹{latest_close:,.2f}"
        )

        st.dataframe(
            input_features.round(4),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Enter hypothetical technical indicators "
            "to explore the model's decision behaviour."
        )

        c1, c2 = st.columns(2)

        with c1:

            sma20 = st.number_input(
                "SMA 20 (Adjusted Scale)",
                min_value=0.01,
                value=float(
                    latest_features["SMA_20"].iloc[0]
                )
            )

            sma50 = st.number_input(
                "SMA 50 (Adjusted Scale)",
                min_value=0.01,
                value=float(
                    latest_features["SMA_50"].iloc[0]
                )
            )

            adjusted_price = st.number_input(
                "Adjusted Closing Price",
                min_value=0.01,
                value=float(
                    latest_record[
                        "adjusted_close"
                    ].iloc[0]
                )
            )

        with c2:

            rsi = st.number_input(
                "RSI 14",
                min_value=0.0,
                max_value=100.0,
                value=float(
                    latest_features["RSI_14"].iloc[0]
                )
            )

            daily_return = st.number_input(
                "Daily Return (%)",
                min_value=-99.99,
                value=float(
                    latest_features[
                        "Daily_Return"
                    ].iloc[0]
                )
            )

        relative20 = (
            adjusted_price / sma20 - 1
        ) * 100

        relative50 = (
            adjusted_price / sma50 - 1
        ) * 100

        input_features = pd.DataFrame([{

            "SMA_20": sma20,

            "SMA_50": sma50,

            "RSI_14": rsi,

            "Daily_Return": daily_return,

            "Price_to_SMA_20": relative20,

            "Price_to_SMA_50": relative50

        }])[feature_columns]

        st.write(
            "**Automatically Calculated Features**"
        )

        st.dataframe(
            input_features.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Custom inputs are hypothetical and "
            "may not represent real market conditions."
        )

    if st.button(
        "Generate AI Recommendation",
        type="primary",
        use_container_width=True
    ):

        if not np.isfinite(
            input_features.to_numpy(dtype=float)
        ).all():

            st.error("Invalid input features.")

        else:

            prediction, score, probabilities = (
                predict_stock(input_features)
            )

            st.divider()

            left, right = st.columns(2)

            with left:

                recommendation_card(
                    prediction,
                    score
                )

            with right:

                st.plotly_chart(
                    probability_chart(
                        probabilities
                    ),
                    use_container_width=True
                )

            messages = {

                "BUY": (
                    "The model predicts a next-session "
                    "return of at least +1%."
                ),

                "HOLD": (
                    "The model predicts a next-session "
                    "return between -1% and +1%."
                ),

                "SELL": (
                    "The model predicts a next-session "
                    "return of -1% or lower."
                )
            }

            st.info(messages[prediction])

            result = input_features.copy()

            result["Recommendation"] = prediction
            result["Model_Score"] = score
            result["Input_Mode"] = prediction_mode

            for label, probability in (
                probabilities.items()
            ):

                result[
                    f"Probability_{label}"
                ] = probability

            st.download_button(
                "Download Prediction Report",
                data=result.to_csv(index=False),
                file_name="ai_prediction.csv",
                mime="text/csv"
            )

            st.warning(
                "The model score is not a calibrated "
                "probability of prediction correctness."
            )


# ============================================================
# 10. HISTORICAL SIGNALS
# ============================================================

elif page == "Historical Signals":

    st.title("📍 Historical AI Trading Signals")

    st.caption(
        "Predictions from the independent test dataset."
    )

    counts = predictions[
        "Predicted_Target"
    ].value_counts()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "BUY Signals",
        int(counts.get("BUY", 0))
    )

    c2.metric(
        "HOLD Signals",
        int(counts.get("HOLD", 0))
    )

    c3.metric(
        "SELL Signals",
        int(counts.get("SELL", 0))
    )

    c4.metric(
        "Total Predictions",
        len(predictions)
    )

    selected_signals = st.multiselect(
        "Select Signals to Display",
        ["BUY", "HOLD", "SELL"],
        default=["BUY", "HOLD", "SELL"]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=predictions["date"],
            y=predictions["close"],
            mode="lines",
            name="Closing Price",
            line=dict(
                color="#38bdf8",
                width=2
            )
        )
    )

    markers = {
        "BUY": "triangle-up",
        "HOLD": "circle",
        "SELL": "triangle-down"
    }

    for signal in selected_signals:

        subset = predictions[
            predictions["Predicted_Target"]
            == signal
        ]

        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["close"],
                mode="markers",
                name=signal,
                marker=dict(
                    color=COLORS[signal],
                    symbol=markers[signal],
                    size=7 if signal == "HOLD" else 12
                ),
                customdata=subset[[
                    "Actual_Target",
                    "Future_Return"
                ]].to_numpy(),
                hovertemplate=(
                    "Date: %{x}<br>"
                    "Price: %{y:.2f}<br>"
                    "Actual: %{customdata[0]}<br>"
                    "Future Return: "
                    "%{customdata[1]:.2f}%"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title="Historical Test Trading Signals",
        yaxis_title="Closing Price (INR)"
    )

    st.plotly_chart(
        style_chart(fig, 550),
        use_container_width=True
    )

    st.caption(
        "Markers represent predictions made after "
        "the corresponding session closes, "
        "not executed trades."
    )

    filtered_predictions = predictions[
        predictions["Predicted_Target"]
        .isin(selected_signals)
    ]

    st.subheader("Historical Prediction Records")

    st.dataframe(
        filtered_predictions,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Historical Predictions",
        data=filtered_predictions.to_csv(
            index=False
        ),
        file_name="historical_predictions.csv",
        mime="text/csv"
    )


# ============================================================
# 11. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("🎯 Machine Learning Model Performance")

    st.caption(
        "Independent testing and evaluation results."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Macro Precision",
        f"{metrics['Macro_Precision']:.4f}"
    )

    c3.metric(
        "Macro Recall",
        f"{metrics['Macro_Recall']:.4f}"
    )

    c4.metric(
        "Macro F1-score",
        f"{metrics['Macro_F1']:.4f}"
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Confusion Matrix",
        "Feature Importance",
        "Decision Tree"
    ])

    with tab1:

        selected_metrics = [
            "Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1",
            "Weighted_F1",
            "Balanced_Accuracy"
        ]

        comparison_long = comparison.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            comparison_long,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text_auto=".3f"
        )

        fig.update_layout(
            title="Baseline vs Decision Tree",
            yaxis_range=[0, 1.1]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "The model has lower test accuracy "
            "than the majority-class baseline. "
            "Its predictive reliability is limited."
        )

    with tab2:

        matrix_path = (
            OUTPUT_DIR / "confusion_matrix.png"
        )

        if matrix_path.is_file():

            st.image(
                str(matrix_path),
                use_container_width=True
            )

        else:

            st.warning(
                "Confusion matrix image not found."
            )

        st.subheader("Classification Report")

        st.dataframe(
            report.round(4),
            use_container_width=True
        )

    with tab3:

        sorted_importance = (
            importance.sort_values("Importance")
        )

        fig = px.bar(
            sorted_importance,
            x="Percentage",
            y="Feature",
            orientation="h",
            text_auto=".2f"
        )

        fig.update_traces(
            marker_color="#38bdf8"
        )

        fig.update_layout(
            title="Decision Tree Feature Importance",
            xaxis_title="Importance (%)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            importance.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Feature importance measures reliance "
            "within the trained tree, not causal impact."
        )

    with tab4:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Tree Depth",
            metadata["actual_tree_depth"]
        )

        c2.metric(
            "Leaf Nodes",
            metadata["leaf_nodes"]
        )

        c3.metric(
            "Training Records",
            metadata["training_records"]
        )

        tree_path = (
            OUTPUT_DIR
            / "decision_tree_visualisation.png"
        )

        if tree_path.is_file():

            st.image(
                str(tree_path),
                use_container_width=True
            )

        else:

            st.warning(
                "Decision Tree image not found."
            )

        st.subheader("Selected Hyperparameters")

        st.json(
            metadata["hyperparameters"]
        )

        rules_path = (
            OUTPUT_DIR
            / "decision_tree_rules.txt"
        )

        if rules_path.is_file():

            with st.expander(
                "View Complete Decision Rules"
            ):

                st.code(
                    rules_path.read_text(
                        encoding="utf-8"
                    ),
                    language="text"
                )

    st.subheader("Generalisation Analysis")

    overfit_path = (
        OUTPUT_DIR / "overfitting_analysis.png"
    )

    if overfit_path.is_file():

        st.image(
            str(overfit_path),
            use_container_width=True
        )


# ============================================================
# 12. ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.title("ℹ️ About the Project")

    st.subheader(
        "AI-Based Stock Market Trading "
        "Recommendation System Using Machine Learning"
    )

    st.write("""
    This project demonstrates the application of
    Artificial Intelligence and Machine Learning
    in historical stock market analysis.

    A Decision Tree Classifier analyses technical
    indicators to classify the next trading session
    into BUY, HOLD or SELL categories.
    """)

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyse historical NSE stock market data.
    - Calculate technical indicators.
    - Develop a supervised machine learning model.
    - Generate AI-based trading signals.
    - Evaluate predictive performance.
    - Provide an interactive analysis dashboard.
    """)

    st.subheader("System Methodology")

    st.code("""
Historical NSE Dataset
          |
Data Cleaning and Preprocessing
          |
Technical Indicator Calculation
          |
Feature Engineering
          |
Target Label Generation
          |
Decision Tree Training
          |
Model Evaluation
          |
Recommendation Generation
          |
Streamlit Dashboard
    """, language="text")

    st.subheader("Technology Stack")

    st.table(pd.DataFrame({

        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "Matplotlib",
            "Plotly",
            "Joblib",
            "Streamlit"
        ],

        "Purpose": [
            "Programming",
            "Data Processing",
            "Numerical Operations",
            "Machine Learning",
            "Static Visualisation",
            "Interactive Visualisation",
            "Model Persistence",
            "Web Application"
        ]
    }))

    st.subheader("Model Information")

    st.write(
        "**Algorithm:** Decision Tree Classifier"
    )

    st.write(
        "**Input Features:**",
        ", ".join(feature_columns)
    )

    st.write(
        "**Training Records:**",
        metadata["training_records"]
    )

    st.write(
        "**Testing Records:**",
        metadata["testing_records"]
    )

    st.write(
        "**Test Accuracy:**",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

    st.subheader("Project Limitations")

    st.markdown("""
    - Uses historical data for a single stock.
    - Does not provide live market information.
    - Does not consider news or market sentiment.
    - Predictive accuracy is limited.
    - Estimated probabilities are not calibrated.
    - Trading profitability has not been established.
    """)

    st.info(
        "Developed as a Fundamentals of Artificial "
        "Intelligence academic mini project."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    color:#94a3b8;
    font-size:13px;
    padding:12px;
">
    StockAI Analytics | FAI Mini Project |
    B.Tech Information Technology
    <br>
    Educational Prototype — Not Financial Advice
</div>
""", unsafe_allow_html=True)
