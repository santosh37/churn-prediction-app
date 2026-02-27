import streamlit as st
import pandas as pd
import joblib

# Load saved model files
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("Customer Churn Prediction System")
st.write("Fill customer details below to predict churn probability.")

# -----------------------------
# INPUT FORM
# -----------------------------

tenure = st.slider("Tenure (Months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 150.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.selectbox("Payment Method", [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)"
])

tech_support = st.selectbox("Tech Support", ["Yes", "No"])
senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])

# -----------------------------
# PREDICTION
# -----------------------------

if st.button("Predict Churn"):

    # Initialize all features to 0
    input_dict = {col: 0 for col in feature_columns}

    # Fill numeric values
    if "tenure" in input_dict:
        input_dict["tenure"] = tenure
    if "MonthlyCharges" in input_dict:
        input_dict["MonthlyCharges"] = monthly_charges
    if "TotalCharges" in input_dict:
        input_dict["TotalCharges"] = total_charges

    # One-hot encoded fields
    if f"Contract_{contract}" in input_dict:
        input_dict[f"Contract_{contract}"] = 1

    if f"InternetService_{internet_service}" in input_dict:
        input_dict[f"InternetService_{internet_service}"] = 1

    if f"PaymentMethod_{payment_method}" in input_dict:
        input_dict[f"PaymentMethod_{payment_method}"] = 1

    if tech_support == "Yes" and "TechSupport_Yes" in input_dict:
        input_dict["TechSupport_Yes"] = 1

    if senior_citizen == "Yes" and "SeniorCitizen" in input_dict:
        input_dict["SeniorCitizen"] = 1

    input_df = pd.DataFrame([input_dict])

    # Scale input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)
    probability = model.decision_function(input_scaled)

    risk_score = round(float(probability[0]), 2)

    if prediction[0] == 1:
        st.error(f"Customer is likely to churn.\nRisk Score: {risk_score}")
    else:
        st.success(f"Customer is not likely to churn.\nRisk Score: {risk_score}")
