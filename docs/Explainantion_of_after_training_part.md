- What extra experimentation we did with the model evaluation


1. During feature engineering, we created several date-related features, such as Year, Month, Day, Day of Week and Season.

I wanted to investigate whether these temporal features actually helped the model predict AQI more accurately.

So, I trained and compared two Random Forest models:
- One without temporal features.
- Another with temporal features.
Our results:
Model	MAE	RMSE	R²
Without temporal features	17.91	31.94	0.9056
With temporal features	18.11	32.16	0.9043

Finding
 The model without temporal features performed slightly better.

Lesson Learned : Adding more features does not always improve model performance. The usefulness of a feature needs to be tested rather than assumed.

2. City wise evaluation 

Our dataset contained pollution records from multiple cities.

A model may perform well overall but may not perform equally well in every city.

For example, pollution patterns and the available training observations can vary across geographical locations.

So, I evaluated the model separately for each city to understand how its performance changes geographically.

3. AQI represents different levels of air pollution.

I wanted to understand whether our model made similar prediction errors across all pollution levels or whether it struggled more with highly polluted conditions.

So, I grouped the test records according to their actual AQI categories:
- Good
- Satisfactory
- Moderate
- Poor
- Very Poor
Then I calculated MAE and RMSE separately for each category.

4. 4. Feature importance analysis
Question: Which features contributed most to the model's predictions?

Random Forest provides feature importance scores that indicate how much the model relied on different features.

Our results showed:
Feature	Importance
PM2.5 ---> 47.84%
CO ---> 36.18%
NO --->3.73%
PM10 --->3.43%
O3 ---> 1.53%

PM2.5 and CO together accounted for approximately 84% of the model's total feature importance.

What did we learn?

The model relied heavily on PM2.5 and CO while making predictions.

However, feature importance does not prove that these pollutants cause AQI changes. It only describes the model's reliance on those features.