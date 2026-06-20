import streamlit as st
import pandas as pd
import joblib


# Load saved files
model = joblib.load("SVM_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")


st.title("Heart Disease Prediction by Yugal")
st.markdown("Provide the following details")


age = st.slider("Age", 18, 100, 40,
    help="Patient's age in years. Default: 40.")

sex = st.selectbox("Sex", ["M", "F"],
    help="M = Male, F = Female. Default: M.")

chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"],
    help="Type of chest pain. ATA = atypical angina, NAP = non-anginal pain, TA = typical angina, ASY = asymptomatic/no clear chest pain. Default: ATA.")

resting_BP = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120,
    help="Blood pressure when the person is resting. Normal is usually around 120/80 mm Hg. Default: 120.")

cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200,
    help="Serum cholesterol level in blood. Default: 200 mg/dL.")

fasting_BS = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1],
    help="0 = fasting blood sugar is 120 or below. 1 = above 120. Default: 0.")

resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"],
    help="Heart electrical test result at rest. Normal = normal ECG, ST = ST-T wave abnormality, LVH = left ventricular hypertrophy. Default: Normal.")

max_hr = st.slider("Maximum Heart Rate", 60, 220, 150,
    help="Highest heart rate achieved during exercise/test. Default: 150.")

oldpeak = st.number_input("Oldpeak", -3.0, 10.0, 1.0, step=0.1,
    help="ST depression during exercise compared to rest. Higher value may show more heart stress. Default: 1.0.")

exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"],
    help="Chest pain caused by exercise. Y = Yes, N = No. Default: Y.")

st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"],
    help="Slope of the ST segment during peak exercise. Up is usually better, Flat/Down may indicate risk. Default: Up.")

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
        st.error("Heart Disease Risk Detected ")
    else:
        st.success("No Heart Disease Risk Detected")