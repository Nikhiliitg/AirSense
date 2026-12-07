# 01 — Dataset and Problem Understanding

## 1. Problem Statement

Air pollution is a major environmental concern. The Air Quality Index (AQI) provides a numerical representation of air quality based on pollutant concentrations.

The objective of AirSense is to develop a Machine Learning regression model that estimates AQI using pollutant measurements and contextual information such as city and date.

## 2. Dataset Description

**Dataset:** `city_day.csv`

The dataset contains historical daily air-quality observations from multiple Indian cities.

Original dataset dimensions:
- Rows: 29,531
- Columns: 16

### Features available

- City
- Date
- PM2.5(fine inhalable particulate matter with a diameter of 2.5 micrometers or smaller)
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
- Xylene
- AQI
- AQI_Bucket

## 3. Target Variable

**AQI** is the target variable that the regression model attempts to estimate.

`AQI_Bucket` represents the categorical air-quality classification associated with AQI.

## 4. Why This Dataset?

The dataset was selected because:

- It contains historical observations from multiple Indian cities.
- It includes several important air pollutants.
- It provides AQI values as a regression target.
- It allows city-wise and time-based analysis.

## 5. Project Objective

The main objectives are:

1. Understand and preprocess historical air-quality data.
2. Develop meaningful features from pollutant and date information.
3. Train and compare regression models.
4. Evaluate prediction performance using suitable metrics.
5. Build a simple interface for AQI estimation.

## 6. Important Distinction

AirSense uses Machine Learning to estimate AQI from historical patterns. It is an experimental estimation system and does not replace the official CPCB methodology for calculating or reporting AQI.