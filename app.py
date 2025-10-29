import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("churn_model.pkl", "rb"))
model_columns = pickle.load(open("model_columns.pkl", "rb"))  # Load feature columns

st.title("📊 Customer Churn Prediction")

# User Inputs
gender = st.selectbox("Gender", ["Female","Male"])
SeniorCitizen = st.selectbox("Senior Citizen", [0,1])
Partner = st.selectbox("Has Partner", ["No","Yes"])
Dependents = st.selectbox("Has Dependents", ["No","Yes"])
tenure = st.number_input("Tenure", 0, 72)
PhoneService = st.selectbox("Phone Service", ["No","Yes"])
MultipleLines = st.selectbox("Multiple Lines", ["No","Yes"])

MonthlyCharges = st.number_input("Monthly Charges", 0.0)
TotalCharges = st.number_input("Total Charges", 0.0)

# Convert to DataFrame
data = {
    "gender": [gender],
    "SeniorCitizen": [SeniorCitizen],
    "Partner": [Partner],
    "Dependents": [Dependents],
    "tenure": [tenure],
    "PhoneService": [PhoneService],
    "MultipleLines": [MultipleLines],
    "MonthlyCharges": [MonthlyCharges],
    "TotalCharges": [TotalCharges]
}

df = pd.DataFrame(data)

# Encode to match training
df = pd.get_dummies(df, drop_first=True)

# ✅ Reindex to match model input columns
df = df.reindex(columns=model_columns, fill_value=0)

if st.button("Predict"):
    prediction = model.predict(df)[0]
    if prediction == 1:
        st.error("❌ Customer is likely to CHURN")
    else:
        st.success("✅ Customer will NOT churn")
import matplotlib.pyplot as plt
import numpy as np

# Load model columns
with open("model_columns.pkl", "rb") as f:
    model_columns = pickle.load(f)

st.subheader("📊 Feature Importance Chart")

# Get feature importances from model
importances = model.feature_importances_
indices = np.argsort(importances)[::-1]

# Plot the bar chart
fig, ax = plt.subplots()
ax.bar(range(len(importances)), importances[indices])
ax.set_xticks(range(len(importances)))
ax.set_xticklabels([model_columns[i] for i in indices], rotation=90)
ax.set_title("Feature Importance (Churn Prediction)")
ax.set_ylabel("Importance Score")
ax.set_xlabel("Features")

st.pyplot(fig)
