
import logging
import joblib
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CityWiseEvaluator:

    def __init__(self):
        self.root = Path(__file__).resolve().parent.parent
        self.results_dir = self.root / "results"
        self.results_dir.mkdir(exist_ok=True)

    def load_data(self):

        self.train = pd.read_csv(
            self.root / "data/processed/train_features.csv"
        )

        self.test = pd.read_csv(
            self.root / "data/processed/test_features.csv"
        )

        self.model = joblib.load(
            self.root / "models/random_forest.pkl"
        )

        logger.info("Model and datasets loaded.")

    def prepare_data(self):

        X_train = self.train.drop(
            columns=["AQI", "Date"],
            errors="ignore"
        )

        X_test = self.test.drop(
            columns=["AQI", "Date"],
            errors="ignore"
        )

        self.X_train = pd.get_dummies(
            X_train,
            columns=["City", "Season"],
            dtype=int
        )

        self.X_test = pd.get_dummies(
            X_test,
            columns=["City", "Season"],
            dtype=int
        )

        self.X_test = self.X_test.reindex(
            columns=self.X_train.columns,
            fill_value=0
        )

        self.y_test = self.test["AQI"]
        self.cities = self.test["City"]

    def evaluate(self):

        predictions = self.model.predict(self.X_test)

        evaluation_data = pd.DataFrame({
            "City": self.cities,
            "Actual_AQI": self.y_test,
            "Predicted_AQI": predictions
        })

        results = []

        for city, group in evaluation_data.groupby("City"):

            actual = group["Actual_AQI"]
            predicted = group["Predicted_AQI"]

            results.append({
                "City": city,
                "Samples": len(group),
                "MAE": mean_absolute_error(actual, predicted),
                "RMSE": mean_squared_error(actual, predicted) ** 0.5,
                "R2": (
                    r2_score(actual, predicted)
                    if len(group) >= 2 and actual.nunique() > 1
                    else None
                )
            })

        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values("MAE")

        output_path = (
            self.results_dir / "city_wise_evaluation.csv"
        )

        results_df.to_csv(output_path, index=False)

        print("\nCity-wise Model Evaluation")
        print("--------------------------")
        print(results_df.to_string(index=False))

        logger.info("Results saved to %s", output_path)

    def run(self):

        self.load_data()
        self.prepare_data()
        self.evaluate()


if __name__ == "__main__":
    evaluator = CityWiseEvaluator()
    evaluator.run()
