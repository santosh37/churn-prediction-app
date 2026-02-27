import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(page_title="Customer Churn Prediction")

st.title("Customer Churn Prediction System")
st.write("Enter customer details to predict churn")

# Create input form
tenure = st.number_input("Tenure (months)", 0, 100)
monthly_charges = st.number_input("Monthly Charges", 0.0, 10000.0)
total_charges = st.number_input("Total Charges", 0.0, 100000.0)

if st.button("Predict Churn"):

    # Create input dataframe with all features initialized to 0
    input_dict = {col: 0 for col in feature_columns}

    # Fill important numeric fields
    if "tenure" in input_dict:
        input_dict["tenure"] = tenure
    if "MonthlyCharges" in input_dict:
        input_dict["MonthlyCharges"] = monthly_charges
    if "TotalCharges" in input_dict:
        input_dict["TotalCharges"] = total_charges

    input_df = pd.DataFrame([input_dict])

    # Scale input
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is not likely to churn.")
