
import logging
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


logger = logging.getLogger(__name__)


class ModelTrainer:

    def __init__(self, target="AQI"):
        self.target = target
        self.models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        }

    def prepare_data(self, train_df, test_df):

        X_train = train_df.drop(columns=[self.target, "Date"])
        y_train = train_df[self.target]

        X_test = test_df.drop(columns=[self.target, "Date"])
        y_test = test_df[self.target]

        X_train = pd.get_dummies(
            X_train, columns=["City", "Season"], dtype=int
        )

        X_test = pd.get_dummies(
            X_test, columns=["City", "Season"], dtype=int
        )

        X_test = X_test.reindex(
            columns=X_train.columns, fill_value=0
        )

        logger.info("Model data preparation completed.")

        return X_train, X_test, y_train, y_test

    def train_models(self, X_train, y_train):

        for name, model in self.models.items():
            logger.info("Training %s...", name)
            model.fit(X_train, y_train)

        logger.info("All models trained successfully.")

    def evaluate_models(self, X_test, y_test):

        results = []

        for name, model in self.models.items():

            predictions = model.predict(X_test)

            results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
                "R2": r2_score(y_test, predictions)
            })

        return pd.DataFrame(results)

    def save_models(self, output_dir):

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for name, model in self.models.items():

            filename = name.lower().replace(" ", "_") + ".pkl"

            joblib.dump(model, output_dir / filename)

        logger.info("Models saved successfully.")

    def save_results(self, results, output_path):

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        results.to_csv(output_path, index=False)

        logger.info("Evaluation results saved.")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    data_dir = Path("data/processed")

    train_df = pd.read_csv(data_dir / "train_features.csv")
    test_df = pd.read_csv(data_dir / "test_features.csv")

    trainer = ModelTrainer()

    X_train, X_test, y_train, y_test = trainer.prepare_data(
        train_df, test_df
    )

    trainer.train_models(X_train, y_train)

    results = trainer.evaluate_models(X_test, y_test)

    print("\nModel Comparison:")
    print(results.round(3).to_string(index=False))

    trainer.save_models("models")
    trainer.save_results(results, "results/model_comparison.csv")
