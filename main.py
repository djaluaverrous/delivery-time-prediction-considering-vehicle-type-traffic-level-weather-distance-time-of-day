import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# Load dataset
df = pd.read_csv("data/Food_Delivery_Times.csv")

import os

os.makedirs("artifacts", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Tampilkan 5 data pertama
print(df.head())

# Informasi dataset
print("\nINFO DATASET")
print(df.info())

# Statistik dataset
print("\nSTATISTIK DATA")
print(df.describe())

# Cek missing value
print("\nMISSING VALUES")
print(df.isnull().sum())

# Hapus seluruh baris yang memiliki nilai kosong
df = df.dropna()

# Reset index
df = df.reset_index(drop=True)

# Cek ulang
print("\nMISSING VALUES SETELAH CLEANING")
print(df.isnull().sum())

# Simpan versi string untuk visualisasi
df_visual = df.copy()

# # Histogram Delivery Time

plt.figure(figsize=(8,5))

sns.histplot(
     df['Delivery_Time_min'],
     bins=20,
     kde=True
 )

plt.title("Distribution of Delivery Time")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Jumlah")

plt.show()

# # Heatmap correlation
plt.figure(figsize=(8,5))

numeric_df = df.select_dtypes(include=['float64', 'int64'])

sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()

# # Scatter plot distance vs delivery time
plt.figure(figsize=(8,5))

sns.scatterplot(
    x='Distance_km',
    y='Delivery_Time_min',
    data=df_visual
)

plt.title("Distance vs Delivery Time")

plt.show()

# # Boxplot weather vs delivery time
plt.figure(figsize=(8,5))

sns.boxplot(
    x='Weather',
    y='Delivery_Time_min',
    data=df_visual
)

plt.title("Weather vs Delivery Time")

plt.show()

# Encoding categorical data

from sklearn.preprocessing import LabelEncoder

# # Membuat encoder
# le = LabelEncoder()

# # List kolom kategorikal
# categorical_cols = [
#     'Weather',
#     'Traffic_Level',
#     'Time_of_Day',
#     'Vehicle_Type'
# ]

# # Encoding
# for col in categorical_cols:
#     df[col] = le.fit_transform(df[col])

# # Lihat hasil
# df.head()

# Encoding data

weather_encoder = LabelEncoder()
traffic_encoder = LabelEncoder()
time_encoder = LabelEncoder()
vehicle_encoder = LabelEncoder()

weather_encoder.fit(df['Weather'])
traffic_encoder.fit(df['Traffic_Level'])
time_encoder.fit(df['Time_of_Day'])
vehicle_encoder.fit(df['Vehicle_Type'])

# Encode data untuk training model
df["Weather"] = weather_encoder.transform(
    df["Weather"]
)
df["Traffic_Level"] = traffic_encoder.transform(
    df["Traffic_Level"]
)
df["Time_of_Day"] = time_encoder.transform(
    df["Time_of_Day"]
)
df["Vehicle_Type"] = vehicle_encoder.transform(
    df["Vehicle_Type"]
)

# Cek hasil
df.head()

print(weather_encoder.classes_)
print(traffic_encoder.classes_)
print(time_encoder.classes_)
print(vehicle_encoder.classes_)

# Menentukan fitur (X) dan target (Y)

X = df.drop(['Order_ID', 'Delivery_Time_min'], axis=1)

Y = df['Delivery_Time_min']

print("X (Features):")
print(X.head())

print("Y (Target):")
print(Y.head())

# Split data training dan testing

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))

# Import Random Forest

from sklearn.ensemble import RandomForestRegressor

# Membuat model Random Forest

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Training model

model.fit(X_train, y_train)

print("Model berhasil dilatih!")

# Prediksi data testing

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv(
    "artifacts/actual_vs_predicted.csv",
    index=False
)

y_pred_round = np.round(y_pred)

print(y_pred_round[:10])
print(y_pred[:10])

# Evaluasi model

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("MAE :", mae)
print("MSE :", mse)
print("R2 Score :", r2)

metrics_df = pd.DataFrame({
    "Metric": ["MAE","MSE","R2"],
    "Value": [mae,mse,r2]
})

metrics_df.to_csv(
    "artifacts/metrics.csv",
    index=False
)

# # Visualisasi Actual vs Predicted

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Delivery Time")
plt.ylabel("Predicted Delivery Time")

plt.title("Actual vs Predicted Delivery Time")

plt.show()

# Feature Importance

importance = model.feature_importances_

feature_names = X.columns

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
})

# Urutkan dari terbesar
feature_importance_df = feature_importance_df.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance_df)

feature_importance_df.to_csv(
    "artifacts/feature_importance.csv",
    index=False
)

# # Visualisasi Feature Importance

plt.figure(figsize=(10,5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance_df
)

plt.title("Feature Importance")

plt.show()

# Save model dan encoder
import joblib

joblib.dump(
    model,
    "models/delivery_model.pkl"
)

joblib.dump(weather_encoder, "models/weather_encoder.pkl")
joblib.dump(traffic_encoder, "models/traffic_encoder.pkl")
joblib.dump(time_encoder, "models/time_encoder.pkl")
joblib.dump(vehicle_encoder, "models/vehicle_encoder.pkl")

print("Model dan Encoder berhasil disimpan!")

# =========================================
# INPUT DATA BARU
# =========================================

new_data = pd.DataFrame({
    'Distance_km': [10],
    'Weather': [2],
    'Traffic_Level': [1],
    'Time_of_Day': [0],
    'Vehicle_Type': [2],
    'Preparation_Time_min': [15],
    'Courier_Experience_yrs': [3]
})

# Prediksi
prediction = model.predict(new_data)

# Bulatkan hasil
prediction = np.round(prediction)

print("\nPredicted Delivery Time:")
print(prediction[0], "minutes")