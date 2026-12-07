# 07 — Experiments and Evaluation

Additional experiments were performed to understand model performance.

## 1. Temporal Feature Experiment

Compared Random Forest performance with and without temporal features.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Without temporal features | 17.91 | 31.94 | 0.9056 |
| With temporal features | 18.11 | 32.16 | 0.9043 |

**Finding:** Temporal features did not improve model performance in this experiment.

## 2. City-wise Evaluation

The model was evaluated separately for different cities.

Some observations:
- Bengaluru achieved an MAE of 6.69.
- Mumbai achieved an MAE of 8.35.
- Guwahati achieved an MAE of 25.99.
- Ahmedabad showed a much higher MAE of 76.46.

**Finding:** Model performance varies across cities.

## 3. AQI-range-wise Evaluation

The model was also evaluated across different AQI categories.

| AQI Category | Samples | MAE |
|---|---:|---:|
| Good | 923 | 17.28 |
| Satisfactory | 3,884 | 11.09 |
| Moderate | 2,775 | 17.58 |
| Poor | 644 | 32.60 |
| Very Poor | 379 | 31.48 |

**Finding:** The model performed best in the Satisfactory category and showed higher errors in the Poor and Very Poor categories.

## Overall Conclusion

These experiments show that model performance is not uniform across different time-related features, cities and AQI categories.