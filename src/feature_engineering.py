
import pandas as pd
import numpy as np
import logging

from pathlib import Path

logger = logging.getLogger(__name__)


class FeatureEngineer:

    def __init__(self):
        self.season_map = {
            12: "Winter", 1: "Winter", 2: "Winter",
            3: "Pre-Monsoon", 4: "Pre-Monsoon",
            5: "Pre-Monsoon",
            6: "Monsoon", 7: "Monsoon",
            8: "Monsoon", 9: "Monsoon",
            10: "Post-Monsoon", 11: "Post-Monsoon"
        }

    def transform(self, df):
        """Create date-based features."""

        df = df.copy()

        df["Date"] = pd.to_datetime(df["Date"])

        # Extract date components
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day

        df["Day_of_week"] = df["Date"].dt.dayofweek

        # Weekend indicator
        df["Is_weekend"] = (
            df["Day_of_week"] >= 5
        ).astype(int)

        # Seasonal feature
        df["Season"] = df["Month"].map(self.season_map)

        # Cyclical month encoding
        df["Month_sin"] = np.sin(
            2 * np.pi * df["Month"] / 12
        )

        df["Month_cos"] = np.cos(
            2 * np.pi * df["Month"] / 12
        )

        logger.info("Feature engineering completed.")

        return df

    def save_data(self, train_df, test_df):
        """Save feature-engineered datasets."""

        output_dir = Path("data/processed")

        output_dir.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(
            output_dir / "train_features.csv",
            index=False
        )

        test_df.to_csv(
            output_dir / "test_features.csv",
            index=False
        )

        logger.info("Feature-engineered datasets saved.")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    data_dir = Path("data/processed")

    train_df = pd.read_csv(
        data_dir / "train_imputed.csv"
    )

    test_df = pd.read_csv(
        data_dir / "test_imputed.csv"
    )

    engineer = FeatureEngineer()

    train_features = engineer.transform(train_df)
    test_features = engineer.transform(test_df)

    engineer.save_data(
        train_features,
        test_features
    )

    print("Training shape:", train_features.shape)
    print("Testing shape:", test_features.shape)

    print("\nNew features:")
    print([
        "Year", "Month", "Day", "Day_of_week",
        "Is_weekend", "Season", "Month_sin", "Month_cos"
    ])
