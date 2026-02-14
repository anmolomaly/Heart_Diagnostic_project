import streamlit as st
import tensorflow as tf
import joblib
import numpy as np

model = tf.keras.models.load_model('heart_disease_ai_model.keras')
scaler = joblib.load('scaler.pkl')

st.set_page_config(page_title="Heart Disease AI", layout="wide")
st.title("Heart Disease Diagnostic Dashboard")
st.write("Fill in the following inputs to get patient's AI-based risk assessment.")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 1, 100, 50)
    sex = st.selectbox("Sex (1=Male, 0=Female)", [1, 0])
    cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)

with col2:
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", [0, 1])
    restecg = st.selectbox("Resting ECG Results (0-2)", [0, 1, 2])
    thalach = st.number_input("Max Heart Rate Achieved", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina (1=Yes, 0=No)", [0, 1])
    oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 6.0, 1.0)

with col3:
    slope = st.selectbox("Slope of Peak Exercise ST (0-2)", [0, 1, 2])
    ca = st.selectbox("Major Vessels Colored by Fluoroscopy (0-4)", [0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (0-3)", [0, 1, 2, 3])

if st.button("Run Diagnostic Prediction"):
    raw_features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    scaled_features = scaler.transform(raw_features)
    
    prediction_prob = model.predict(scaled_features)
    prediction = (prediction_prob > 0.5).astype("int32")
    prediction_prob=1-prediction_prob
    st.divider()
    if prediction[0][0] < 0.5:
        st.error(f"High Risk of Heart Disease Detected. Confidence: {prediction_prob[0][0]:.2%}")
    else:
        st.success(f"Low Risk of Heart Disease. Confidence: {1 - prediction_prob[0][0]:.2%}")