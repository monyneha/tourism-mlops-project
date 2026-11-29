"""
Streamlit app - Wellness Tourism Package purchase predictor.

Loads the trained model that the GitHub Actions pipeline commits to this folder,
collects customer details from the user, stores them in a DataFrame and shows
the predicted purchase probability.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "best_tourism_model_v1.joblib"
THRESHOLD = 0.5  # must match CLASSIFICATION_THRESHOLD in model_building/train.py

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="🧳")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("" Wellness Tourism Package Predictor")
st.write(
    "Enter a customer's details to estimate how likely they are to purchase the "
    "**Wellness Tourism Package**, so the sales team can prioritise who to contact."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Run the GitHub Actions pipeline first - it trains "
        "the model and commits it to `tourism_project/deployment/`."
    )
    st.stop()

model = load_model()

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
st.subheader("Customer details")
c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital = st.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly income", 1000, 200000, 22000, step=500)
with c2:
    city_tier = st.selectbox("City tier (1 = most developed)", [1, 2, 3])
    persons = st.number_input("Number of people visiting", 1, 10, 3)
    children = st.number_input("Children under 5 visiting", 0, 5, 0)
    trips = st.number_input("Trips per year", 1, 25, 3)
    passport = st.selectbox("Has a valid passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
with c3:
    star = st.selectbox("Preferred hotel star rating", [3, 4, 5])
    contact = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration = st.number_input("Pitch duration (minutes)", 1, 150, 15)
    followups = st.number_input("Number of follow-ups", 1, 10, 4)
    satisfaction = st.slider("Pitch satisfaction score", 1, 5, 3)

# Column names must match the training data exactly
input_df = pd.DataFrame([{
    "Age": age,
    "TypeofContact": contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups,
    "ProductPitched": product,
    "PreferredPropertyStar": float(star),
    "MaritalStatus": marital,
    "NumberOfTrips": float(trips),
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": satisfaction,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": float(children),
    "Designation": designation,
    "MonthlyIncome": float(income),
}])

with st.expander("Inputs sent to the model"):
    st.dataframe(input_df, use_container_width=True)

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
if st.button("Predict", type="primary"):
    probability = float(model.predict_proba(input_df)[0, 1])
    st.metric("Purchase probability", f"{probability:.1%}")
    if probability >= THRESHOLD:
        st.success(" Likely to purchase the Wellness Tourism Package - worth contacting.")
    else:
        st.warning(" Unlikely to purchase the Wellness Tourism Package.")
