# 06 — Model Interpretation

## Feature Importance

Feature importance was calculated using the trained Random Forest model.

Top contributing features according to the model:

| Feature | Importance |
|---|---:|
| PM2.5 | 47.84% |
| CO | 36.18% |
| NO | 3.73% |
| PM10 | 3.43% |
| O3 | 1.53% |

## Observations

- PM2.5 has the highest feature importance.
- CO is the second most important feature.
- The model relies heavily on these two features for its predictions.

Feature importance shows how much the model relies on a feature. It does not prove a causal relationship.

## Model Diagnostics

We also generated:
- Actual vs Predicted AQI plot
- Residual plot
- Prediction results CSV

Residual is calculated as:

`Residual = Actual AQI - Predicted AQI`

- Positive residual: Underprediction.
- Negative residual: Overprediction.

These plots help us understand the model's prediction errors.