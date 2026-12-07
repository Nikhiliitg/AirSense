
# AirSense - Experimental Analysis

## Experiment 1: Temporal Feature Comparison

In our AirSense project, temporal features are features extracted from the Date column. They help the model capture time-related patterns in air pollution

We created these temporal features-
Year , Month , Day , Day_of_week , Is_weekend , Season

## Why need them ??
->Air pollution can vary with seasons, months and weather-related patterns. We wanted to check whether adding date-based information improves AQI estimation.


Two Random Forest models were evaluated using the same
chronological train-test split.

The model without temporal features achieved:
- MAE: 17.91
- RMSE: 31.94
- R2: 0.9056

The model with temporal features achieved:
- MAE: 18.11
- RMSE: 32.16
- R2: 0.9043

Temporal features did not improve performance in this experiment.

## Experiment 2: City-wise Evaluation

The Random Forest model was evaluated separately
across individual cities.

Observations:
- Bengaluru achieved the lowest MAE (6.69).
- Guwahati achieved an MAE of 25.99 and R2 of 0.854.
- Aizawl showed a negative R2 (-1.495).
- Ahmedabad showed a substantially higher MAE (76.46).

The results indicate that model performance varies
across cities and that overall metrics do not fully
represent location-specific prediction performance.

## Conclusion

The experiments demonstrate the importance of
feature evaluation and location-wise model assessment.

Further investigation may be required to improve
performance in cities with higher prediction errors.
