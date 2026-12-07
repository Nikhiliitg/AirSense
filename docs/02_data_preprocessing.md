# 02 — Data Preprocessing

## What Was Done?

1. Loaded the original `city_day.csv` dataset.
2. Checked the dataset shape, columns and missing values.
3. Converted the Date column into datetime format.
4. Checked and removed duplicate records. No duplicates were found.
5. Removed rows where AQI was missing.
6. Dropped `AQI_Bucket` because it is derived from AQI and could cause target leakage.
7. Dropped `Xylene` because around 61.32% of its values were missing.
8. Split the data chronologically into training and testing sets (80:20).

## Why Was It Done?

- Missing AQI values cannot be used as target values for supervised learning.
- Removing `AQI_Bucket` prevents target leakage.
- Dropping Xylene avoids using a feature with too many missing values.
- Chronological splitting helps evaluate the model on later dates.

## Result

After removing rows with missing AQI and dropping the selected columns, the dataset contained 24,850 rows and 14 columns before imputation.

**Output files:**
- `train.csv`
- `test.csv`