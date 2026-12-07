
import streamlit as st
import pandas as pd
from datetime import date
from src.predict import AQIPredictor

st.set_page_config(
    page_title="AirSense | AQI Estimator",
    page_icon="🌍",
    layout="centered"
)


@st.cache_resource
def load_predictor():
    predictor = AQIPredictor(
        model_path="models/random_forest.pkl",
        training_data_path="data/processed/train_features.csv"
    )
    predictor.load_model()
    return predictor


def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    elif aqi <= 500:
        return "Severe"
    return "Above standard AQI scale"


st.title("🌍 AirSense")
st.subheader("Machine Learning Based AQI Estimation")
st.write(
    "Estimate Air Quality Index using pollutant "
    "measurements and a trained machine learning model."
)

# Load city names from training data
training_data = pd.read_csv(
    "data/processed/train_features.csv"
)
cities = sorted(training_data["City"].dropna().unique())

st.divider()

st.header("Enter Environmental Measurements")

city = st.selectbox("Select City", cities)
selected_date = st.date_input("Select Date", value=date.today())

st.subheader("Pollutant Concentrations")

col1, col2 = st.columns(2)

pollutants = {}

with col1:
    pollutants["PM2.5"] = st.number_input("PM2.5", min_value=0.0, value=45.0)
    pollutants["PM10"] = st.number_input("PM10", min_value=0.0, value=90.0)
    pollutants["NO"] = st.number_input("NO", min_value=0.0, value=10.0)
    pollutants["NO2"] = st.number_input("NO2", min_value=0.0, value=20.0)
    pollutants["NOx"] = st.number_input("NOx", min_value=0.0, value=25.0)
    pollutants["NH3"] = st.number_input("NH3", min_value=0.0, value=8.0)

with col2:
    pollutants["CO"] = st.number_input("CO", min_value=0.0, value=1.0)
    pollutants["SO2"] = st.number_input("SO2", min_value=0.0, value=12.0)
    pollutants["O3"] = st.number_input("O3", min_value=0.0, value=30.0)
    pollutants["Benzene"] = st.number_input("Benzene", min_value=0.0, value=2.0)
    pollutants["Toluene"] = st.number_input("Toluene", min_value=0.0, value=5.0)

st.divider()

if st.button("Predict AQI", type="primary", use_container_width=True):
    try:
        predictor = load_predictor()

        input_data = {
            "City": city,
            "Date": selected_date.strftime("%Y-%m-%d"),
            **pollutants
        }

        prediction = predictor.predict(input_data)
        category = get_aqi_category(prediction)

        st.success("AQI estimation completed!")

        st.metric("Estimated AQI", f"{prediction:.2f}")
        st.subheader(f"Air Quality Category: {category}")

        st.caption(
            "This is a model-based estimate using the supplied "
            "pollutant measurements, not a live monitoring result."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")
