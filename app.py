import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Page config
st.set_page_config(page_title="Crypto Volatility Predictor", layout="wide")

st.title("📈 Cryptocurrency Volatility Prediction Dashboard")
st.write(
    "Machine Learning model to predict future cryptocurrency market volatility."
)


# 1. Load Model and Dataset
@st.cache_resource
def load_model():
    return joblib.load("volatility_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("crypto_features.csv")


model = load_model()
data = load_data()

# Feature columns list (exact same order as training)
feature_cols = list(
    data.drop(columns=["Target_Volatility"])
    .select_dtypes(include=[np.number])
    .columns
)

# Sidebar for User Input
st.sidebar.header("⚙️ Input Market Indicators")
st.sidebar.write("Adjust values to predict volatility:")

# Default values ga dataset lo last row values tisukuntunnam
latest_row = data.iloc[-1]
user_inputs = {}

for col in feature_cols:
    default_val = float(latest_row[col])
    user_inputs[col] = st.sidebar.number_input(
        label=col, value=default_val, format="%.4f"
    )

# Main Dashboard Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("🔮 Volatility Prediction")
    input_df = pd.DataFrame([user_inputs])

    if st.button("Predict Volatility", type="primary"):
        prediction = model.predict(input_df)[0]
        st.metric(label="Predicted Target Volatility", value=f"{prediction:.5f}")

        # Risk Level Indicator
        if prediction > 0.04:
            st.error("⚠️ High Volatility Risk! Market swings are expected.")
        elif prediction > 0.02:
            st.warning("⚡ Moderate Volatility. Normal market fluctuations.")
        else:
            st.success("✅ Low Volatility. Market is relatively stable.")

with col2:
    st.subheader("📊 Historical Volatility Trend (Last 100 Days)")
    chart_data = data.tail(100).set_index("Date")[
        ["Volatility_7", "Target_Volatility"]
    ]
    st.line_chart(chart_data)

# Dataset Preview
st.subheader("📋 Recent Processed Data")
st.dataframe(data.tail(10), use_container_width=True)

# 6