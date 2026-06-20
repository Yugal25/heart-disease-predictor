import streamlit as st
import pandas as pd
import joblib


# Load saved files
model = joblib.load("SVM_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")


st.title("Heart Disease Prediction by Yugal 💕")
st.markdown("Provide the following details")


# User inputs
age = st.slider("Age", 18, 100, 40)

sex = st.selectbox(
    "Sex",
    ["M", "F"]
)

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_BP = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    min_value=80,
    max_value=200,
    value=120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    min_value=100,
    max_value=600,
    value=200
)

fasting_BS = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Maximum Heart Rate",
    60,
    220,
    150
)

oldpeak = st.number_input(
    "Oldpeak",
    min_value=-3.0,
    max_value=10.0,
    value=1.0,
    step=0.1
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"]
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)
if st.button("Predict"):

    input_data = pd.DataFrame({
        "Age": [age],
        "RestingBP": [resting_BP],
        "MaxHR": [max_hr],
        "Oldpeak": [oldpeak],
        "FastingBS": [fasting_BS],

        "Sex_M": [1 if sex == "M" else 0],

        "ChestPainType_ATA": [1 if chest_pain == "ATA" else 0],
        "ChestPainType_NAP": [1 if chest_pain == "NAP" else 0],

        "ExerciseAngina_Y": [1 if exercise_angina == "Y" else 0],

        "ST_Slope_Flat": [1 if st_slope == "Flat" else 0],
        "ST_Slope_Up": [1 if st_slope == "Up" else 0],

        "IsOld": [1 if age >= 55 else 0],
        "HeartWork": [resting_BP + max_hr]
    })

    input_data = input_data.reindex(columns=expected_columns, fill_value=0)

    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled)[0]

    if prediction == 1:
        st.error("⚠️ Heart Disease Risk Detected")
    else:
        st.success("✅ No Heart Disease Risk Detected")