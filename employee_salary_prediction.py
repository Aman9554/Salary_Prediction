import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💼",
    layout="centered"
)

# ---------------- Load Model ----------------
model = xgb.XGBRegressor()
model.load_model("salary_model.json")

scaler = joblib.load("scaler.pkl")

# ---------------- Title ----------------
st.title("💼 Employee Salary Prediction")
st.write("Fill all employee details and click Predict Salary.")

# ---------------- Input Fields ----------------

age = st.number_input(
    "Age",
    min_value=18,
    max_value=70,
    value=25
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

education = st.selectbox(
    "Education",
    ["Diploma", "Bachelor", "Master", "PhD"]
)

experience = st.number_input(
    "Experience (Years)",
    min_value=0,
    max_value=40,
    value=2
)

department = st.selectbox(
    "Department",
    ["Operations", "IT", "Finance", "Sales", "HR", "Marketing"]
)

job_level = st.selectbox(
    "Job Level",
    ["Junior", "Mid", "Senior", "Lead", "Manager"]
)

performance = st.slider(
    "Performance Rating",
    1,
    5,
    3
)

certifications = st.number_input(
    "Certifications",
    min_value=0,
    max_value=20,
    value=2
)

overtime = st.number_input(
    "Overtime Hours",
    min_value=0,
    max_value=100,
    value=10
)

remote = st.selectbox(
    "Remote Work",
    ["No", "Yes"]
)

city = st.selectbox(
    "City",
    ["Hyderabad", "Mumbai", "Pune", "Chennai", "Bangalore", "Delhi"]
)

tenure = st.number_input(
    "Company Tenure",
    min_value=0,
    max_value=40,
    value=2
)

projects = st.number_input(
    "Projects Completed",
    min_value=0,
    max_value=100,
    value=5
)

skill = st.slider(
    "Skill Score",
    0,
    100,
    70
)
# ---------------- Encoding ----------------

gender = 1 if gender == "Male" else 0

education_map = {
    "Diploma": 0,
    "Bachelor": 1,
    "Master": 2,
    "PhD": 3
}

department_map = {
    "Operations": 0,
    "IT": 1,
    "Finance": 2,
    "Sales": 3,
    "HR": 4,
    "Marketing": 5
}

job_level_map = {
    "Junior": 1,
    "Mid": 2,
    "Senior": 3,
    "Lead": 4,
    "Manager": 5
}

remote = 1 if remote == "Yes" else 0

city_map = {
    "Hyderabad": 0,
    "Mumbai": 1,
    "Pune": 2,
    "Chennai": 3,
    "Bangalore": 4,
    "Delhi": 5
}

# ---------------- Prediction ----------------

if st.button("Predict Salary"):

    data = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "Education": [education_map[education]],
        "Experience_Years": [experience],
        "Department": [department_map[department]],
        "Job_Level": [job_level_map[job_level]],
        "Performance_Rating": [performance],
        "Certifications": [certifications],
        "Overtime_Hours": [overtime],
        "Remote_Work": [remote],
        "City": [city_map[city]],
        "Company_Tenure": [tenure],
        "Projects_Completed": [projects],
        "Skill_Score": [skill]
    })

    # Feature Scaling
    data_scaled = scaler.transform(data)

    # Prediction
    prediction = model.predict(data_scaled)

    st.success(
        f"Predicted Annual Salary : ₹ {prediction[0]:.2f} LPA"
    )