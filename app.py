import streamlit as st
import pandas as pd
import joblib

model = joblib.load('F:\Desktop\AI-ML Projects\HeartDisease\KNN_heart.pkl')
scaler = joblib.load('F:\Desktop\AI-ML Projects\HeartDisease\scaler.pkl')
expected_columns = joblib.load('F:\Desktop\AI-ML Projects\HeartDisease\column.pkl')

st.title("Heart Disease Prediction App")

st.write("This app predicts the likelihood of heart disease based on user input.")

st.markdown("""
### Instructions:
            
            """)

age = st.slider("Age", min_value=1, max_value=100, value=30)
sex = st.selectbox("Sex", options=["Male", "Female"])
chestpain = st.selectbox("Chest Pain Type", options=["ATA", "NAP", "ASY", "TA"])
resting_bp = st.slider("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
cholesterol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1])
resting_ecg = st.selectbox("Resting ECG", options=["Normal", "ST", "LVH"])
max_hr = st.slider("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
exercise_angina = st.selectbox("Exercise Induced Angina", options=["Y", "N"])
oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
st_slope = st.selectbox("ST Slope", options=["Up", "Flat", "Down"])

if st.button("Predict"):
    input_df = pd.DataFrame({
        'age': [age],
        'sex': [1 if sex == "Male" else 0],
        'cp': [chestpain],  
        'trestbps': [resting_bp],
        'chol': [cholesterol],
        'fbs': [fasting_bs],
        'restecg': [resting_ecg],
        'thalach': [max_hr],
        'exang': [1 if exercise_angina == "Y" else 0],
        'oldpeak': [oldpeak],
        'slope': [st_slope]
    })

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[expected_columns]

    # Scale the input
    scaled_input = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")