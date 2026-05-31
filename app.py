import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("models/delivery_model.pkl")

weather_encoder = joblib.load(
    "models/weather_encoder.pkl"
)

traffic_encoder = joblib.load(
    "models/traffic_encoder.pkl"
)

time_encoder = joblib.load(
    "models/time_encoder.pkl"
)

vehicle_encoder = joblib.load(
    "models/vehicle_encoder.pkl"
)

df = pd.read_csv(
    "data/Food_Delivery_Times.csv"
)

df["Weather"] = df["Weather"].fillna(
    df["Weather"].mode()[0]
)

df["Traffic_Level"] = df["Traffic_Level"].fillna(
    df["Traffic_Level"].mode()[0]
)

df["Time_of_Day"] = df["Time_of_Day"].fillna(
    df["Time_of_Day"].mode()[0]
)

df["Courier_Experience_yrs"] = df[
    "Courier_Experience_yrs"
].fillna(
    df["Courier_Experience_yrs"].median()
)

feature_importance_df = pd.read_csv(
    "artifacts/feature_importance.csv"
)

actual_pred_df = pd.read_csv(
    "artifacts/actual_vs_predicted.csv"
)

metrics_df = pd.read_csv(
    "artifacts/metrics.csv"
)

# ==========================
# PAGE CONFIG
# ==========================
st.set_page_config(
    page_title="Delivery Prediction Dashboard",
    page_icon="🚚",
    layout="wide"
)

# ==========================
# HEADER
# ==========================
st.title("🚚 Food Delivery Time Prediction Dashboard")

st.markdown("""
Dashboard Machine Learning untuk memprediksi waktu pengiriman makanan menggunakan **Random Forest Regression**.
""")

tab1, tab2, tab3 = st.tabs([
    "🚀 Prediction",
    "📊 Model Analysis",
    "📈 Data Exploration"
])

# ==========================
# SIDEBAR
# ==========================
st.sidebar.header("📊 Model Information")

st.sidebar.write("**Algorithm:** Random Forest Regression")
st.sidebar.write("**Dataset:** Food Delivery Times")
st.sidebar.write("**Target:** Delivery_Time_min")

# Hasil evaluasi model
st.sidebar.subheader("📈 Model Performance")

# st.sidebar.metric("R² Score", "0.7766")
# st.sidebar.metric("MAE", "7.06")
# st.sidebar.metric("MSE", "100.12")

r2 = metrics_df.loc[
    metrics_df["Metric"]=="R2",
    "Value"
].values[0]

mae = metrics_df.loc[
    metrics_df["Metric"]=="MAE",
    "Value"
].values[0]

mse = metrics_df.loc[
    metrics_df["Metric"]=="MSE",
    "Value"
].values[0]

st.sidebar.metric(
    "R² Score",
    f"{r2:.4f}"
)

st.sidebar.metric(
    "MAE",
    f"{mae:.2f}"
)

st.sidebar.metric(
    "MSE",
    f"{mse:.2f}"
)

with tab1:

    st.header("📝 Delivery Time Prediction")

    col_metric1, col_metric2, col_metric3 = st.columns(3)

    col_metric1.metric("R² Score", f"{r2:.4f}")
    col_metric2.metric("MAE", f"{mae:.2f}")
    col_metric3.metric("MSE", f"{mse:.2f}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        distance = st.number_input(
            "Distance (km)",
            min_value=0.0,
            value=10.0
        )

        weather = st.selectbox(
            "Weather",
            weather_encoder.classes_
        )

        traffic = st.selectbox(
            "Traffic Level",
            traffic_encoder.classes_
        )

        time_of_day = st.selectbox(
            "Time of Day",
            time_encoder.classes_
        )

    with col2:

        vehicle = st.selectbox(
            "Vehicle Type",
            vehicle_encoder.classes_
        )

        prep_time = st.number_input(
            "Preparation Time (minutes)",
            min_value=0,
            value=15
        )

        experience = st.number_input(
            "Courier Experience (years)",
            min_value=0,
            value=3
        )

    weather_encoded = weather_encoder.transform([weather])[0]
    traffic_encoded = traffic_encoder.transform([traffic])[0]
    time_encoded = time_encoder.transform([time_of_day])[0]
    vehicle_encoded = vehicle_encoder.transform([vehicle])[0]

    if st.button("🚀 Predict Delivery Time"):

        input_data = pd.DataFrame({
            "Distance_km": [distance],
            "Weather": [weather_encoded],
            "Traffic_Level": [traffic_encoded],
            "Time_of_Day": [time_encoded],
            "Vehicle_Type": [vehicle_encoded],
            "Preparation_Time_min": [prep_time],
            "Courier_Experience_yrs": [experience]
        })

        prediction = model.predict(input_data)

        prediction = round(prediction[0])

        st.success(
            f"🚚 Estimated Delivery Time: {prediction} minutes"
        )

        summary = pd.DataFrame({
            "Feature": [
                "Distance",
                "Weather",
                "Traffic",
                "Time of Day",
                "Vehicle",
                "Preparation Time",
                "Experience"
            ],
            "Value": [
                distance,
                weather,
                traffic,
                time_of_day,
                vehicle,
                prep_time,
                experience
            ]
        })

        st.subheader("📋 Prediction Summary")

        st.table(summary)

with tab2:

    st.header("📊 Model Analysis")

    st.subheader("Feature Importance")

    colors = [
        "#FF6384",
        "#36A2EB",
        "#FFCE56",
        "#4BC0C0",
        "#9966FF",
        "#FF9F40",
        "#8BC34A"
    ]

    fig, ax = plt.subplots(figsize=(10,5))

    ax.barh(
        feature_importance_df["Feature"],
        feature_importance_df["Importance"],
        color=colors
    )

    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    ax.set_title("Feature Importance")

    plt.tight_layout()

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("🎯 Actual vs Predicted")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(
        actual_pred_df["Actual"],
        actual_pred_df["Predicted"]
    )

    ax.plot(
        [
            actual_pred_df["Actual"].min(),
            actual_pred_df["Actual"].max()
        ],
        [
            actual_pred_df["Actual"].min(),
            actual_pred_df["Actual"].max()
        ],
        color="red"
    )

    ax.set_xlabel("Actual Value")
    ax.set_ylabel("Predicted Value")

    st.pyplot(fig)

# ===================
# Histogram Delivery Time
# ===================

with tab3:
    st.header(
    "📈 Distribution of Delivery Time"
    )
    
    fig, ax = plt.subplots(
    figsize=(8,5))
    
    sns.histplot(
    df["Delivery_Time_min"],
    bins=20,
    kde=True,
    ax=ax)
    
    st.pyplot(fig)
    
    df_corr = df.copy()

    df_corr["Weather"] = weather_encoder.transform(
    df_corr["Weather"])
    
    df_corr["Traffic_Level"] = traffic_encoder.transform(
    df_corr["Traffic_Level"])
    
    df_corr["Time_of_Day"] = time_encoder.transform(
    df_corr["Time_of_Day"])
    
    df_corr["Vehicle_Type"] = vehicle_encoder.transform(
    df_corr["Vehicle_Type"]
    )
    
    st.header(
    "🔥 Correlation Heatmap")
    fig, ax = plt.subplots(
    figsize=(10,6))
    
    sns.heatmap(
    df_corr.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    ax=ax)
    
    st.pyplot(fig)
    
    st.header(
    "📍 Distance vs Delivery Time")
    
    fig, ax = plt.subplots(
    figsize=(8,5))
    
    sns.scatterplot(
    data=df,
    x="Distance_km",
    y="Delivery_Time_min",
    ax=ax)
    
    st.pyplot(fig)
    
    st.header(
    "🌦 Weather vs Delivery Time")
    
    fig, ax = plt.subplots(
    figsize=(8,5))
    
    sns.boxplot(
    data=df,
    x="Weather",
    y="Delivery_Time_min",
    ax=ax)
    
    st.pyplot(fig)

# ==========================
# FOOTER
# ==========================

st.markdown("---")
st.caption(
    "Built with Streamlit, Scikit-Learn, Pandas, Matplotlib, and Random Forest Regression."
)