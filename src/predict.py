
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)


class AQIPredictor:

    def __init__(self, model_path, training_data_path):
        self.model_path = Path(model_path)
        self.training_data_path = Path(training_data_path)

        self.model = None
        self.feature_columns = None

        self.pollutant_columns = [
            "PM2.5", "PM10", "NO", "NO2", "NOx",
            "NH3", "CO", "SO2", "O3", "Benzene", "Toluene"
        ]

    def load_model(self):

        self.model = joblib.load(self.model_path)

        train_df = pd.read_csv(self.training_data_path)

        X_train = train_df.drop(columns=["AQI", "Date"])

        X_train = pd.get_dummies(
            X_train,
            columns=["City", "Season"],
            dtype=int
        )

        self.feature_columns = X_train.columns.tolist()

        logger.info("Model and training features loaded.")

    def create_features(self, input_data):

        df = pd.DataFrame([input_data])

        df["Date"] = pd.to_datetime(df["Date"])

        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        df["Day_of_week"] = df["Date"].dt.dayofweek

        df["Is_weekend"] = (
            df["Day_of_week"] >= 5
        ).astype(int)

        month = df["Month"]

        df["Season"] = np.select(
            [
                month.isin([12, 1, 2]),
                month.isin([3, 4, 5]),
                month.isin([6, 7, 8, 9]),
                month.isin([10, 11])
            ],
            [
                "Winter",
                "Pre-Monsoon",
                "Monsoon",
                "Post-Monsoon"
            ]
        )

        df["Month_sin"] = np.sin(
            2 * np.pi * df["Month"] / 12
        )

        df["Month_cos"] = np.cos(
            2 * np.pi * df["Month"] / 12
        )

        df = df.drop(columns=["Date"])

        df = pd.get_dummies(
            df,
            columns=["City", "Season"],
            dtype=int
        )

        df = df.reindex(
            columns=self.feature_columns,
            fill_value=0
        )

        return df

    def predict(self, input_data):

        if self.model is None:
            self.load_model()

        missing = [
            column for column in self.pollutant_columns
            if column not in input_data or pd.isna(input_data[column])
        ]

        if missing:
            raise ValueError(
                f"Missing pollutant values: {missing}"
            )

        features = self.create_features(input_data)

        prediction = self.model.predict(features)[0]

        return round(float(prediction), 2)


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    predictor = AQIPredictor(
        model_path="models/random_forest.pkl",
        training_data_path="data/processed/train_features.csv"
    )

    sample_input = {
        "City": "Guwahati",
        "Date": "2026-11-27",
        "PM2.5": 45.0,
        "PM10": 90.0,
        "NO": 10.0,
        "NO2": 20.0,
        "NOx": 25.0,
        "NH3": 8.0,
        "CO": 1.0,
        "SO2": 12.0,
        "O3": 30.0,
        "Benzene": 2.0,
        "Toluene": 5.0
    }

    predicted_aqi = predictor.predict(sample_input)

    print("\nAirSense AQI Prediction")
    print("-----------------------")
    print("City:", sample_input["City"])
    print("Predicted AQI:", predicted_aqi)
