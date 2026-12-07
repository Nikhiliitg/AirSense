
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error


class AQIRangeEvaluator:

    def __init__(self):
        self.model = joblib.load("models/random_forest.pkl")
        self.train = pd.read_csv("data/processed/train_features.csv")
        self.test = pd.read_csv("data/processed/test_features.csv")

    def prepare_data(self):
        X_train = self.train.drop(columns=["AQI", "Date"])
        X_test = self.test.drop(columns=["AQI", "Date"])

        categorical_cols = [
            col for col in ["City", "Season"]
            if col in X_train.columns
        ]

        X_train = pd.get_dummies(
            X_train, columns=categorical_cols, dtype=int
        )
        X_test = pd.get_dummies(
            X_test, columns=categorical_cols, dtype=int
        )

        X_test = X_test.reindex(
            columns=X_train.columns, fill_value=0
        )

        return X_test, self.test["AQI"]

    def evaluate(self):
        X_test, y_test = self.prepare_data()
        predictions = self.model.predict(X_test)

        results = pd.DataFrame({
            "Actual_AQI": y_test.values,
            "Predicted_AQI": predictions
        })

        bins = [-np.inf, 50, 100, 200, 300, 400, 500, np.inf]

        labels = [
            "Good",
            "Satisfactory",
            "Moderate",
            "Poor",
            "Very Poor",
            "Severe",
            "Above 500"
        ]

        results["AQI_Category"] = pd.cut(
            results["Actual_AQI"],
            bins=bins,
            labels=labels
        )

        evaluation = results.groupby(
            "AQI_Category", observed=False
        ).apply(
            lambda group: pd.Series({
                "Samples": len(group),
                "MAE": mean_absolute_error(
                    group["Actual_AQI"],
                    group["Predicted_AQI"]
                ) if len(group) else np.nan,
                "RMSE": np.sqrt(mean_squared_error(
                    group["Actual_AQI"],
                    group["Predicted_AQI"]
                )) if len(group) else np.nan
            })
        ).reset_index()

        evaluation.to_csv(
            "results/aqi_range_evaluation.csv",
            index=False
        )

        print("\nAQI Range-wise Evaluation")
        print("-------------------------")
        print(evaluation.to_string(index=False))


if __name__ == "__main__":
    evaluator = AQIRangeEvaluator()
    evaluator.evaluate()
