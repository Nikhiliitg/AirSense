# 09 — Streamlit Dashboard

## What Was Done?

A simple interactive dashboard was developed using Streamlit.

The dashboard allows users to:

1. Select a city.
2. Select a date.
3. Enter pollutant measurements.
4. Click the Predict AQI button.
5. View the estimated AQI and its category.

## Why Was It Done?

The dashboard provides an easy way to interact with the trained model without writing Python code.

## Technology Used

- Streamlit
- Python
- Scikit-learn
- Pandas
- Joblib

## How to Run?

From the project root, execute:

```bash
streamlit run app.py
```

## Result

Users can interact with AirSense through a simple web-based interface and obtain AQI estimates from their inputs.