# 05 — Model Training

## What Was Done?

Two regression models were trained:

1. Linear Regression
2. Random Forest Regressor

Both models were trained using the processed training dataset and evaluated on the test dataset.

## Why Were These Models Selected?

- Linear Regression provides a simple baseline.
- Random Forest can learn complex and non-linear patterns in data.
- Comparing both helps identify the better-performing model.

## Evaluation Metrics

- **MAE:** Average absolute prediction error.
- **RMSE:** Gives more importance to large prediction errors.
- **R² Score:** Measures how well the model explains variation in AQI.

## Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 25.377 | 37.279 | 0.871 |
| Random Forest | 18.105 | 32.160 | 0.904 |

## Conclusion

Random Forest performed better than Linear Regression across all three evaluation metrics.

Random Forest achieved approximately 28.7% lower MAE than Linear Regression.

Therefore, Random Forest was selected for the prediction pipeline.

**Saved models:**
- `linear_regression.pkl`
- `random_forest.pkl`