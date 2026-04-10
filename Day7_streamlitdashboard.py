import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load dataset
data = pd.read_csv("cleaned_credit_data.csv")
data.columns = data.columns.str.replace(" ", "_")

# Load model and features
model = joblib.load("default_model.pkl")
feature_columns = joblib.load("features.pkl")

# Title
st.title("Accounts Receivable Default Risk Dashboard")

# Dataset Preview
st.subheader("Dataset Preview")
st.dataframe(data)
# -------------------------
# KPI Indicators
# -------------------------

total_customers = len(data)
total_defaults = data["default_payment_next_month"].sum()
default_rate = (total_defaults / total_customers) * 100

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", total_customers)
col2.metric("Total Defaults", total_defaults)
col3.metric("Default Rate (%)", round(default_rate, 2))

# -------------------------
# Graph 1 Default vs Non Defualt
# -------------------------

st.subheader("Default vs Non Default Customers")
fig1, ax1 = plt.subplots()
sns.countplot(x="default_payment_next_month", data=data, ax=ax1)
plt.title("Default vs Non Default")
st.pyplot(fig1)

# --------------------------
# Graph 2 Age Distribution
# --------------------------

st.subheader("Customer Age Distribution")
fig2, ax2 = plt.subplots()
ax2.hist(data["AGE"], bins=20)
st.pyplot(fig2)

# ---------------------------------
# Graph 3 Credit Limit Distribution
# ---------------------------------

st.subheader("Credit Limit Distribution")
fig3, ax3 = plt.subplots()
ax3.hist(data["LIMIT_BAL"], bins=20)
st.pyplot(fig3)

# -------------------------
# Prediction Section
# -------------------------

st.subheader("Predict Default Risk")

limit_bal = st.number_input("Credit Limit", 10000, 1000000)
age = st.number_input("Age", 18, 100)
bill_amt1 = st.number_input("Last Bill Amount", 0, 500000)

if st.button("Predict Risk"):
    # Create input dictionary with all features
    input_dict = {col: 0 for col in feature_columns}

    # Fill user inputs
    if "LIMIT_BAL" in input_dict:
        input_dict["LIMIT_BAL"] = limit_bal
    if "AGE" in input_dict:
        input_dict["AGE"] = age
    if "BILL_AMT1" in input_dict:
        input_dict["BILL_AMT1"] = bill_amt1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_dict])

    # Prediction
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.error("⚠ HIGH DEFAULT RISK")
    else:
        st.success("✅ LOW DEFAULT RISK")

