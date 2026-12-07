# 08 — Prediction Pipeline

## What Was Done?

A separate prediction pipeline was developed using the trained Random Forest model.

The `AQIPredictor` class:
1. Loads the saved Random Forest model.
2. Accepts city, date and pollutant measurements.
3. Creates the required date-based features.
4. Converts categorical inputs into the required numerical format.
5. Aligns input features with the model's training features.
6. Generates the predicted AQI.

## Why Was It Done?

The prediction pipeline allows us to use the trained model on new user-provided inputs without retraining it.

## Sample Prediction

For an illustrative Guwahati input, the model predicted:

**AQI: 121.66**

This was a sample prediction using manually supplied pollutant values, not a live AQI reading.

## Result

The trained model can now be reused to estimate AQI for new inputs.