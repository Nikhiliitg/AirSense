
import logging
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)


class ModelDiagnostics:

    def __init__(self, model_path, target="AQI"):
        self.model_path = Path(model_path)
        self.target = target

    def load_model(self):
        model = joblib.load(self.model_path)
        logger.info("Random Forest model loaded.")
        return model

    def prepare_test_data(self, train_df, test_df):

        X_train = train_df.drop(columns=[self.target, "Date"])
        X_test = test_df.drop(columns=[self.target, "Date"])

        y_test = test_df[self.target]

        X_train = pd.get_dummies(
            X_train,
            columns=["City", "Season"],
            dtype=int
        )

        X_test = pd.get_dummies(
            X_test,
            columns=["City", "Season"],
            dtype=int
        )

        X_test = X_test.reindex(
            columns=X_train.columns,
            fill_value=0
        )

        return X_test, y_test

    def generate_predictions(self, model, X_test, y_test):

        predictions = model.predict(X_test)

        results = pd.DataFrame({
            "Actual_AQI": y_test.values,
            "Predicted_AQI": predictions
        })

        results["Error"] = (
            results["Actual_AQI"] - results["Predicted_AQI"]
        )

        return results

    def save_predictions(self, results):

        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        results.to_csv(
            output_dir / "predictions.csv",
            index=False
        )

        logger.info("Predictions saved.")

    def plot_actual_vs_predicted(self, results):

        plt.figure(figsize=(8, 6))

        plt.scatter(
            results["Actual_AQI"],
            results["Predicted_AQI"],
            alpha=0.4
        )

        min_value = min(
            results["Actual_AQI"].min(),
            results["Predicted_AQI"].min()
        )

        max_value = max(
            results["Actual_AQI"].max(),
            results["Predicted_AQI"].max()
        )

        plt.plot(
            [min_value, max_value],
            [min_value, max_value],
            linestyle="--"
        )

        plt.xlabel("Actual AQI")
        plt.ylabel("Predicted AQI")
        plt.title("Actual vs Predicted AQI")

        plt.tight_layout()
        plt.savefig("results/actual_vs_predicted.png", dpi=300)
        plt.close()

    def plot_residuals(self, results):

        plt.figure(figsize=(8, 6))

        plt.scatter(
            results["Predicted_AQI"],
            results["Error"],
            alpha=0.4
        )

        plt.axhline(y=0, linestyle="--")

        plt.xlabel("Predicted AQI")
        plt.ylabel("Residual (Actual - Predicted)")
        plt.title("Residual Plot")

        plt.tight_layout()
        plt.savefig("results/residual_plot.png", dpi=300)
        plt.close()

        logger.info("Diagnostic plots saved.")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    data_dir = Path("data/processed")

    train_df = pd.read_csv(data_dir / "train_features.csv")
    test_df = pd.read_csv(data_dir / "test_features.csv")

    diagnostics = ModelDiagnostics(
        model_path="models/random_forest.pkl"
    )

    model = diagnostics.load_model()

    X_test, y_test = diagnostics.prepare_test_data(
        train_df, test_df
    )

    results = diagnostics.generate_predictions(
        model, X_test, y_test
    )

    diagnostics.save_predictions(results)
    diagnostics.plot_actual_vs_predicted(results)
    diagnostics.plot_residuals(results)

    print("\nSample Predictions:")
    print(results.head(10).round(2).to_string(index=False))

    print("\nResidual Summary:")
    print(results["Error"].describe().round(2))
    
    print("\nAQI Range Analysis:")

    print("Minimum AQI:", test_df["AQI"].min())
    print("Maximum AQI:", test_df["AQI"].max())

    print(
        "Records above 500:",
        (test_df["AQI"] > 500).sum()
    )

    print(
        "Percentage above 500:",
        round((test_df["AQI"] > 500).mean() * 100, 2),
        "%"
    )
    print("\nTRAIN AQI ANALYSIS")
    print("Maximum:", train_df["AQI"].max())
    print("Above 500:", (train_df["AQI"] > 500).sum())

    print("\nTEST RECORDS ABOVE 500")

    high_aqi = test_df[test_df["AQI"] > 500]

    print(
        high_aqi[
            ["City", "Date", "AQI", "PM2.5", "PM10", "CO"]
        ].head(15).to_string(index=False))
