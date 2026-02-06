import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="Rajanan/visit-with-us-mlops", filename="best_prediction_model.joblib")
model = joblib.load(model_path)

# ----------------------------------
# Streamlit UI
# ----------------------------------
st.title("Wellness Tourism Package Prediction")
st.write("""
This application predicts whether a customer is likely to purchase the 
**Wellness Tourism Package** based on customer demographics and interaction details.
""")

# ----------------------------------
# User Input Section
# ----------------------------------
st.subheader("Customer Details")

Age = st.number_input("Age", min_value=18, max_value=80, value=35)
CityTier = st.selectbox("City Tier", [1, 2, 3])
Gender = st.selectbox("Gender", ["Male", "Female"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
Occupation = st.selectbox("Occupation", ["Salaried", "Freelancer", "Self Employed", "Other"])
Designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "Other"])

st.subheader("Travel & Financial Details")

NumberOfPersonVisiting = st.number_input("Number of People Visiting", min_value=1, max_value=10, value=2)
NumberOfChildrenVisiting = st.number_input("Number of Children (Below 5)", min_value=0, max_value=5, value=0)
PreferredPropertyStar = st.selectbox("Preferred Hotel Rating", [3, 4, 5])
NumberOfTrips = st.number_input("Average Number of Trips per Year", min_value=0, max_value=20, value=3)
Passport = st.selectbox("Passport Available", [0, 1])
OwnCar = st.selectbox("Owns a Car", [0, 1])
MonthlyIncome = st.number_input("Monthly Income", min_value=5000, max_value=500000, value=50000)

st.subheader("Customer Interaction Details")

TypeofContact = st.selectbox("Type of Contact", ["Company Invited", "Self Inquiry"])
ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe"])
PitchSatisfactionScore = st.slider("Pitch Satisfaction Score", 1, 5, 3)
NumberOfFollowups = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=2)
DurationOfPitch = st.number_input("Duration of Pitch (minutes)", min_value=1, max_value=60, value=15)

# ----------------------------------
# Assemble input into DataFrame
# ----------------------------------
input_data = pd.DataFrame([{
    "Age": Age,
    "CityTier": CityTier,
    "Gender": Gender,
    "MaritalStatus": MaritalStatus,
    "Occupation": Occupation,
    "Designation": Designation,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "PreferredPropertyStar": PreferredPropertyStar,
    "NumberOfTrips": NumberOfTrips,
    "Passport": Passport,
    "OwnCar": OwnCar,
    "MonthlyIncome": MonthlyIncome,
    "TypeofContact": TypeofContact,
    "ProductPitched": ProductPitched,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "NumberOfFollowups": NumberOfFollowups,
    "DurationOfPitch": DurationOfPitch
}])

# ----------------------------------
# Prediction
# ----------------------------------
if st.button("Predict Purchase"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success(f"✅ Customer is **likely to purchase** the Wellness Package  
        (Probability: {probability:.2f})")
    else:
        st.warning(f"❌ Customer is **unlikely to purchase** the Wellness Package  
        (Probability: {probability:.2f})")
