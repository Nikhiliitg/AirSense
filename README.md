# 🌍 AirSense — Machine Learning Based AQI Estimation

## 1. Project Overview

AirSense is a Machine Learning project that estimates the Air Quality Index (AQI) using pollutant measurements and city-related information.

The project uses historical air-quality data from different Indian cities to train regression models and estimate AQI values.

It also provides a simple interactive dashboard where users can enter pollutant measurements and obtain an AQI estimate.

**Main Goal:** To build an end-to-end Machine Learning system for AQI estimation, from data preprocessing and model development to prediction and visualization.

---

## 2. Problem Statement

Air pollution is a major environmental concern. Monitoring air quality helps people understand the pollution level around them.

The objective of AirSense is to develop a Machine Learning model that learns patterns from historical pollutant measurements and estimates AQI.

The project also studies how model performance changes across different cities and AQI categories.

---

## 3. Dataset Description

**Dataset:** `city_day.csv`

The dataset contains historical daily air-quality observations from multiple Indian cities.

Original dataset:
- Rows: 29,531
- Columns: 16

### Features used

- City
- Date
- PM2.5
- PM10
- NO
- NO2
- NOx
- NH3
- CO
- SO2
- O3
- Benzene
- Toluene

**Target Variable:** AQI

The `AQI_Bucket` column was removed because it is derived from AQI and could cause target leakage.

The `Xylene` feature was also removed because approximately 61.32% of its values were missing.

---

## 4. Project Workflow

The project follows these steps:

1. Dataset collection and understanding
2. Data preprocessing
3. Missing-value handling
4. Feature engineering
5. Model training
6. Model comparison
7. Feature importance analysis
8. Model diagnostics
9. Additional experiments
10. Prediction pipeline development
11. Streamlit dashboard development

---

## 5. Data Preprocessing

The following operations were performed:

- Checked dataset structure and missing values.
- Converted the Date column into datetime format.
- Checked and removed duplicate records. No duplicates were found.
- Removed rows where AQI was missing.
- Dropped AQI_Bucket to prevent target leakage.
- Dropped Xylene due to high missingness.
- Split the data chronologically into training and testing sets (80:20).

After removing rows with missing AQI and dropping selected columns, the dataset contained 24,850 rows and 14 columns before imputation.

### Train-Test Split

A chronological split was used.

Earlier dates were used for training, while later dates were used for testing.

This helps evaluate the model on observations from a later period.

---

## 6. Missing-Value Handling

A city-wise median imputation method was implemented.

- Missing pollutant values were filled using the median of the corresponding city.
- Global training medians were used as a fallback when city-specific medians were unavailable.
- Imputation values were calculated using training data only.

Median was selected because pollutant data can contain extreme values, which may affect the mean.

---

## 7. Feature Engineering

Additional features were created from the Date column.

### Temporal Features

- Year
- Month
- Day
- Day_of_week
- Is_weekend
- Season
- Month_sin
- Month_cos

Season categories:
- Winter
- Pre-Monsoon
- Monsoon
- Post-Monsoon

Sine and cosine encoding was used to represent the cyclical nature of months.

The City and Season columns were converted into numerical features using One-Hot Encoding.

---

## 8. Model Development

Two regression algorithms were trained and compared.

### Linear Regression

Linear Regression was used as a baseline model to understand the basic relationship between input features and AQI.

### Random Forest Regressor

Random Forest was selected because it can learn non-linear patterns and relationships between features.

Configuration:
- Number of trees: 100
- Random state: 42

### Model Comparison

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 25.377 | 37.279 | 0.871 |
| Random Forest | 18.105 | 32.160 | 0.904 |

### Observation

Random Forest performed better across all three evaluation metrics.

Its MAE was approximately 28.7% lower than Linear Regression.

Therefore, Random Forest was selected for the prediction pipeline.

---

## 9. Feature Importance

Feature importance was extracted from the trained Random Forest model.

Top features:

| Feature | Importance |
|---|---:|
| PM2.5 | 47.84% |
| CO | 36.18% |
| NO | 3.73% |
| PM10 | 3.43% |
| O3 | 1.53% |

### Observation

PM2.5 and CO had the highest feature importance.

This indicates that the trained model relied heavily on these features when generating predictions.

Feature importance does not establish a causal relationship.

---

## 10. Model Evaluation and Experiments

Additional experiments were conducted to understand the model's behaviour.

### Experiment 1: Temporal Feature Comparison

Two Random Forest models were compared.

| Feature Setup | MAE | RMSE | R² |
|---|---:|---:|---:|
| Without Temporal Features | 17.91 | 31.94 | 0.9056 |
| With Temporal Features | 18.11 | 32.16 | 0.9043 |

**Finding:** Adding temporal features did not improve model performance in this experiment.

### Experiment 2: City-wise Evaluation

The model was evaluated separately for different cities.

Selected results:

| City | MAE |
|---|---:|
| Bengaluru | 6.69 |
| Mumbai | 8.35 |
| Guwahati | 25.99 |
| Aizawl | 26.43 |
| Ahmedabad | 76.46 |

**Finding:** Model performance varies across cities. Some cities have considerably higher prediction errors.

### Experiment 3: AQI-range-wise Evaluation

The model was evaluated across different AQI categories.

| AQI Category | Samples | MAE |
|---|---:|---:|
| Good | 923 | 17.28 |
| Satisfactory | 3,884 | 11.09 |
| Moderate | 2,775 | 17.58 |
| Poor | 644 | 32.60 |
| Very Poor | 379 | 31.48 |

**Finding:** The model performed best in the Satisfactory category. Errors were higher in the Poor and Very Poor categories.

No Severe or Above 500 test samples were available in this evaluation.

### Overall Experimental Conclusion

These experiments helped us understand that overall model performance does not tell the complete story.

Performance can vary across cities and pollution levels. Additional feature engineering does not always guarantee better results.

---

## 11. Prediction Pipeline

A separate prediction pipeline was developed using the `AQIPredictor` class.

The pipeline:

1. Loads the trained Random Forest model.
2. Accepts city, date and pollutant measurements.
3. Generates the required features.
4. Converts categorical inputs into numerical form.
5. Aligns the input with the model's training features.
6. Generates the AQI estimate.

### Sample Prediction

An illustrative input for Guwahati produced:

**Predicted AQI: 121.66**

This was a manually supplied example, not a live AQI reading.

---

## 12. Streamlit Dashboard

A simple interactive dashboard was developed using Streamlit.

Users can:

- Select a city.
- Select a date.
- Enter pollutant measurements.
- Click the Predict AQI button.
- View the predicted AQI and its category.

### Run the Dashboard

```bash
streamlit run app.py
```

---

## 13. Technology Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Model Storage:** Joblib
- **Visualization:** Matplotlib
- **Dashboard:** Streamlit

---

## 14. Project Structure

```text
AirSense/
│
├── data/
│   ├── raw/
│   │   └── city_day.csv
│   │
│   └── processed/
│       ├── train.csv
│       ├── test.csv
│       ├── train_imputed.csv
│       ├── test_imputed.csv
│       ├── train_features.csv
│       └── test_features.csv
│
├── models/
│   ├── linear_regression.pkl
│   └── random_forest.pkl
│
├── results/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── feature_importance.png
│   ├── predictions.csv
│   ├── actual_vs_predicted.png
│   ├── residual_plot.png
│   ├── temporal_feature_experiment.csv
│   ├── city_wise_evaluation.csv
│   └── aqi_range_evaluation.csv
│
├── src/
│   ├── preprocessing.py
│   ├── imputation.py
│   ├── feature_engineering.py
│   ├── model_preparation.py
│   ├── model_training.py
│   ├── feature_analysis.py
│   ├── model_diagnostics.py
│   ├── temporal_experiment.py
│   ├── city_wise_evaluation.py
│   ├── aqi_range_evaluation.py
│   └── predict.py
│
├── docs/
│   ├── README.md
│   ├── 01_dataset_and_problem.md
│   ├── 02_data_preprocessing.md
│   ├── 03_missing_value_handling.md
│   ├── 04_feature_engineering.md
│   ├── 05_model_training.md
│   ├── 06_model_interpretation.md
│   ├── 07_experiments_and_evaluation.md
│   ├── 08_prediction_pipeline.md
│   ├── 09_streamlit_dashboard.md
│   └── 10_limitations_and_future_work.md
│
├── app.py
└── requirements.txt
```

---

## 15. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

---

## 16. Limitations

- The model uses historical air-quality data.
- Pollutant values must currently be entered manually.
- The system does not provide live AQI monitoring.
- The current model does not forecast future AQI.
- Prediction performance varies across cities and AQI categories.
- Median imputation may not always represent actual pollutant measurements.

## 17. Future Improvements

- Integrate a reliable live air-quality data source.
- Test the model using newer datasets.
- Improve prediction performance for cities with higher errors.
- Explore better handling of extreme AQI values.
- Develop future AQI forecasting as a separate task.

---

## 18. Final Conclusion

AirSense demonstrates an end-to-end Machine Learning workflow for AQI estimation using historical air-quality data.

The project compares regression models, studies feature importance, evaluates performance across cities and AQI categories, and provides a simple dashboard for generating predictions.

The experiments also highlight the limitations of the model and the importance of detailed evaluation beyond overall performance metrics.