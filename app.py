""" This is an app for house price prediction. Consists of fields such as area, bedrooms, bathrooms, floors, age, location, and parking.
    Display the estimated price using a linear regression model based on selected features using a correlation matrix.
""" 
import os
import sys
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

# Imported from main.py
from main_import import (LRM, preprocess, encoder, categorical_columns,
                  selected_features, clean_data)

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")

locations = sorted(clean_data["Location"].unique())

#Two columns created
col1, col2 = st.columns(2)
with col1:
    area = st.number_input("House area (sq ft)", 100, 20000, 2000, step=50)
    bedrooms = st.number_input("Number of bedrooms", 1, 10, 3)
    bathrooms = st.number_input("Number of bathrooms", 1, 10, 2)
    floors = st.number_input("Number of floors", 1, 5, 2)
with col2:
    age = st.number_input("Property age", 0, 100, 10)
    location = st.selectbox("Location", locations)
    parking = st.radio("Parking", ["Yes", "No"], horizontal=True)
#Button created
if st.button("Predict Price", type="primary"):
# One row encoded exactly like the notebook training data
    raw = pd.DataFrame([{
        "Area": area, "Number_of_Bedrooms": bedrooms,
        "Number_of_Bathrooms": bathrooms, "Number_of_Floors": floors,
        "Property_Age": age, "Location": location, "Parking": parking}])
    enc = pd.DataFrame(
        encoder.transform(raw[categorical_columns]),
        columns=encoder.get_feature_names_out(categorical_columns)).astype(int)
    row = pd.concat([raw.drop(columns=categorical_columns), enc], axis=1)

    price = max(float(LRM.predict(row[selected_features])[0]), 0)
    st.success(f"Estimated price: **PKR {price:,.0f}**  ({price / 1e6:.2f} million)")

    if f"Parking_{parking}" not in selected_features:
        st.info("Parking is not used by the model: the notebook's correlation filter dropped it.")

