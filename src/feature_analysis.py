
import logging
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)


class FeatureAnalyzer:

    def __init__(self, model_path, data_path):
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)

    def load_model(self):
        model = joblib.load(self.model_path)
        logger.info("Random Forest model loaded.")
        return model

    def get_feature_names(self):
        df = pd.read_csv(self.data_path)

        X = df.drop(columns=["AQI", "Date"])

        X = pd.get_dummies(
            X,
            columns=["City", "Season"],
            dtype=int
        )

        return X.columns

    def analyze(self, model, feature_names):

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            by="Importance",
            ascending=False
        )

        return importance_df

    def save_results(self, importance_df):

        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        importance_df.to_csv(
            output_dir / "feature_importance.csv",
            index=False
        )

        logger.info("Feature importance saved.")

    def plot_importance(self, importance_df):

        top_features = importance_df.head(15).sort_values(
            by="Importance"
        )

        plt.figure(figsize=(10, 7))

        plt.barh(
            top_features["Feature"],
            top_features["Importance"]
        )

        plt.xlabel("Importance")
        plt.ylabel("Features")
        plt.title("Random Forest Feature Importance")

        plt.tight_layout()

        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        plt.savefig(
            output_dir / "feature_importance.png",
            dpi=300
        )

        plt.close()

        logger.info("Feature importance chart saved.")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    analyzer = FeatureAnalyzer(
        model_path="models/random_forest.pkl",
        data_path="data/processed/train_features.csv"
    )

    model = analyzer.load_model()

    feature_names = analyzer.get_feature_names()

    importance_df = analyzer.analyze(
        model,
        feature_names
    )

    print("\nTop 15 Important Features:")
    print(importance_df.head(15).round(4).to_string(index=False))

    analyzer.save_results(importance_df)
    analyzer.plot_importance(importance_df)
