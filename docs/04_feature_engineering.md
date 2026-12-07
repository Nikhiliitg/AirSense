# 04 — Feature Engineering

## What Was Done?

Created additional features from the Date column:

- `Year`
- `Month`
- `Day`
- `Day_of_week`
- `Is_weekend`
- `Season`
- `Month_sin`
- `Month_cos`

The City and Season columns were also converted into numerical form using One-Hot Encoding.

## Why Was It Done?

- Pollution levels may change with time and seasons.
- Weekday and weekend patterns may affect pollution.
- Sine and cosine encoding represent the cyclical nature of months.
- Machine Learning models require categorical inputs to be represented numerically.

## Result

The dataset now contains additional date-based features that can be used during model training.

**Output files:**
- `train_features.csv`
- `test_features.csv`