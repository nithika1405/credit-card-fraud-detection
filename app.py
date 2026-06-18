import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/fraud_model.pkl")
features = joblib.load("models/features.pkl")

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "Predict whether a transaction is Fraudulent or Legitimate."
)

category = st.selectbox(
    "Transaction Category",
    [
        "shopping_pos",
        "shopping_net",
        "food_dining",
        "gas_transport",
        "misc_net",
        "misc_pos",
        "grocery_net",
        "grocery_pos",
        "health_fitness",
        "home",
        "kids_pets",
        "personal_care",
        "travel",
        "entertainment"
    ]
)

gender = st.selectbox("Gender", ["M", "F"])

amt = st.number_input(
    "Transaction Amount",
    min_value=0.0
)

lat = st.number_input("Latitude")

long = st.number_input("Longitude")

city_pop = st.number_input(
    "City Population",
    min_value=0
)

unix_time = st.number_input(
    "Unix Time",
    min_value=0
)

merch_lat = st.number_input(
    "Merchant Latitude"
)

merch_long = st.number_input(
    "Merchant Longitude"
)

if st.button("Predict"):

    data = pd.DataFrame({
        'category':[category],
        'amt':[amt],
        'gender':[gender],
        'lat':[lat],
        'long':[long],
        'city_pop':[city_pop],
        'unix_time':[unix_time],
        'merch_lat':[merch_lat],
        'merch_long':[merch_long]
    })

    data = pd.get_dummies(
        data,
        columns=['category','gender']
    )

    for col in features:
        if col not in data.columns:
            data[col] = 0

    data = data[features]

    prediction = model.predict(data)[0]

    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.error(
            f"⚠ Fraud Transaction Detected\n\nConfidence: {probability*100:.2f}%"
        )
    else:
        st.success(
            f"✅ Legitimate Transaction\n\nConfidence: {(1-probability)*100:.2f}%"
        )