import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Electric Demand Forecasting",
    page_icon="⚡",
    layout="wide"
)

# -----------------------------
# Title
# -----------------------------
st.title("⚡ Electric Demand Forecasting")
st.markdown("""
Predict future electricity demand using historical consumption data.

### Dataset Format
Upload a CSV file with the following columns:

| Date | Demand |
|------|--------|
|2024-01-01|120|
|2024-01-02|125|
|2024-01-03|118|

""")

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    # Read Data
    df = pd.read_csv(uploaded_file)

    # Convert Date
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort by Date
    df = df.sort_values("Date")

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # Plot Historical Data
    st.subheader("Historical Electricity Demand")

    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(df["Date"], df["Demand"], color="blue", linewidth=2)
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    ax.grid(True)

    st.pyplot(fig)

    # -----------------------------
    # Prepare Data
    # -----------------------------
    df["Day"] = np.arange(len(df))

    X = df[["Day"]]
    y = df["Demand"]

    # Train Model
    model = LinearRegression()
    model.fit(X, y)

    # Predictions
    df["Predicted"] = model.predict(X)

    # -----------------------------
    # Compare Actual vs Predicted
    # -----------------------------
    st.subheader("Actual vs Predicted")

    fig2, ax2 = plt.subplots(figsize=(10,4))

    ax2.plot(df["Date"], df["Demand"],
             label="Actual",
             linewidth=2)

    ax2.plot(df["Date"], df["Predicted"],
             label="Predicted",
             linewidth=2)

    ax2.legend()

    st.pyplot(fig2)

    # -----------------------------
    # Forecast Future
    # -----------------------------
    st.subheader("Future Demand Forecast")

    future_days = st.slider(
        "Forecast Days",
        min_value=1,
        max_value=30,
        value=7
    )

    future_index = np.arange(
        len(df),
        len(df)+future_days
    )

    future_prediction = model.predict(
        future_index.reshape(-1,1)
    )

    future_dates = pd.date_range(
        start=df["Date"].max()+pd.Timedelta(days=1),
        periods=future_days
    )

    forecast_df = pd.DataFrame({
        "Date": future_dates,
        "Forecast Demand": future_prediction
    })

    st.dataframe(forecast_df)

    # Forecast Plot
    fig3, ax3 = plt.subplots(figsize=(10,5))

    ax3.plot(
        df["Date"],
        df["Demand"],
        label="Historical Demand",
        linewidth=2
    )

    ax3.plot(
        future_dates,
        future_prediction,
        color="red",
        marker="o",
        linewidth=2,
        label="Forecast"
    )

    ax3.set_xlabel("Date")
    ax3.set_ylabel("Demand")
    ax3.legend()
    ax3.grid(True)

    st.pyplot(fig3)

    # Download
    csv = forecast_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Forecast",
        csv,
        "forecast.csv",
        "text/csv"
    )

else:
    st.info("Upload a CSV file to start forecasting.")