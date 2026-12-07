# 03 — Missing Value Handling

## What Was Done?

A city-wise median imputation method was implemented.

1. Calculated the median pollutant values for each city using training data.
2. Filled missing values using the corresponding city's median.
3. Used the global training median as a fallback when a city-specific median was unavailable.
4. Applied the same fitted values to both training and testing data.

## Why Was It Done?

- Pollution levels can vary between cities.
- Median is less affected by extreme values than mean.
- City-wise imputation helps preserve differences between cities.
- Using training data only prevents data leakage from the test set.

## Result

Missing pollutant values were handled without removing additional rows.

**Output files:**
- `train_imputed.csv`
- `test_imputed.csv`