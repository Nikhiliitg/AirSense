
import pandas as pd
import numpy as np
import logging

from pathlib import Path

logger = logging.getLogger(__name__)


class CityWiseImputer:

    def __init__(self, city_column="City", target="AQI"):
        self.city_column = city_column
        self.target = target

        self.city_medians = None
        self.global_medians = None
        self.features = None

    def fit(self, train_df):
        """Learn city-wise and global medians from training data."""

        numeric_columns = train_df.select_dtypes(
            include=np.number
        ).columns

        self.features = [
            col for col in numeric_columns
            if col != self.target
        ]

        self.global_medians = train_df[
            self.features
        ].median()

        self.city_medians = (
            train_df.groupby(self.city_column)[self.features]
            .median()
        )

        if self.global_medians.isnull().any():
            raise ValueError(
                "Some features have no valid training values."
            )

        logger.info("Imputation statistics learned.")
        return self

    def transform(self, df):
        """Apply learned imputation statistics."""

        if self.global_medians is None:
            raise ValueError("Call fit() before transform().")

        df = df.copy()

        for feature in self.features:

            city_median = df[self.city_column].map(
                self.city_medians[feature]
            )

            df[feature] = (
                df[feature]
                .fillna(city_median)
                .fillna(self.global_medians[feature])
            )

        logger.info("Missing values imputed successfully.")

        return df

    def check_missing_values(self, df):
        """Check remaining missing values."""

        return df.isnull().sum()[
            df.isnull().sum() > 0
        ]

    def save_data(self, train_df, test_df):
        """Save imputed datasets."""

        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(
            output_dir / "train_imputed.csv", index=False
        )

        test_df.to_csv(
            output_dir / "test_imputed.csv", index=False
        )

        logger.info("Imputed datasets saved successfully.")


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    data_dir = Path("data/processed")

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    imputer = CityWiseImputer()

    imputer.fit(train_df)

    train_imputed = imputer.transform(train_df)
    test_imputed = imputer.transform(test_df)

    print("Training missing values:")
    print(imputer.check_missing_values(train_imputed))

    print("\nTesting missing values:")
    print(imputer.check_missing_values(test_imputed))

    imputer.save_data(train_imputed, test_imputed)
