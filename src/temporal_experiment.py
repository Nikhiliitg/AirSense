
import logging
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TemporalFeatureExperiment:

    def __init__(self):
        self.root = Path(__file__).resolve().parent.parent
        self.results_dir = self.root / "results"
        self.results_dir.mkdir(exist_ok=True)

    def load_data(self):
        self.base_train = pd.read_csv(
            self.root / "data/processed/train_imputed.csv"
        )
        self.base_test = pd.read_csv(
            self.root / "data/processed/test_imputed.csv"
        )

        self.feature_train = pd.read_csv(
            self.root / "data/processed/train_features.csv"
        )
        self.feature_test = pd.read_csv(
            self.root / "data/processed/test_features.csv"
        )

        logger.info("Datasets loaded successfully.")

    
    def prepare_data(self, train, test):

        X_train = train.drop(
            columns=["AQI", "Date"],
            errors="ignore"
        )
        y_train = train["AQI"]

        X_test = test.drop(
            columns=["AQI", "Date"],
            errors="ignore"
        )
        y_test = test["AQI"]

        # Encode only categorical columns that exist
        categorical_cols = [
            col for col in ["City", "Season"]
            if col in X_train.columns
        ]

        X_train = pd.get_dummies(
            X_train,
            columns=categorical_cols,
            dtype=int
        )

        X_test = pd.get_dummies(
            X_test,
            columns=categorical_cols,
            dtype=int
        )

        # Align test columns with training columns
        X_test = X_test.reindex(
            columns=X_train.columns,
            fill_value=0
        )

        return X_train, X_test, y_train, y_test


    def evaluate(self, X_train, X_test, y_train, y_test, name):

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        return {
            "Experiment": name,
            "MAE": mean_absolute_error(y_test, predictions),
            "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
            "R2": r2_score(y_test, predictions)
        }

    def run(self):

        self.load_data()

        baseline = self.prepare_data(
            self.base_train,
            self.base_test
        )

        temporal = self.prepare_data(
            self.feature_train,
            self.feature_test
        )

        results = []

        results.append(
            self.evaluate(*baseline, "Without Temporal Features")
        )

        results.append(
            self.evaluate(*temporal, "With Temporal Features")
        )

        results_df = pd.DataFrame(results)

        output_path = (
            self.results_dir / "temporal_feature_experiment.csv"
        )

        results_df.to_csv(output_path, index=False)

        print("\nTemporal Feature Experiment")
        print("---------------------------")
        print(results_df.to_string(index=False))

        logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    experiment = TemporalFeatureExperiment()
    experiment.run()
