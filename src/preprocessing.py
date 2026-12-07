
import pandas as pd
import numpy as np
import logging

from pathlib import Path

logger = logging.getLogger(__name__)


class DataPreprocessor:

    def __init__(self, data_path):
        self.data_path = Path(data_path)
        self.df = None

    def load_data(self):
        """Load raw dataset."""
        try:
            self.df = pd.read_csv(self.data_path)
            logger.info("Dataset loaded successfully.")
            return self.df

        except FileNotFoundError:
            logger.error("Dataset file not found: %s", self.data_path)
            raise

    def inspect_data(self):
        """Inspect dataset structure and missing values."""
        if self.df is None:
            raise ValueError("Load the dataset first.")

        logger.info("Dataset shape: %s", self.df.shape)
        logger.info("Duplicate rows: %s", self.df.duplicated().sum())

        missing = pd.DataFrame({
            "Missing_Count": self.df.isnull().sum(),
            "Missing_Percentage": (
                self.df.isnull().mean() * 100
            ).round(2)
        })

        return missing[missing["Missing_Count"] > 0]

    def remove_duplicates(self):
        """Remove duplicate records."""
        before = len(self.df)
        self.df = self.df.drop_duplicates().copy()
        removed = before - len(self.df)

        logger.info("Removed %d duplicate rows.", removed)
        return self.df

    def convert_date(self):
        """Convert Date column into datetime format."""
        self.df["Date"] = pd.to_datetime(
            self.df["Date"], errors="coerce"
        )
        logger.info("Date conversion completed.")
        return self.df
    
    def remove_missing_target(self):
        """Remove records where AQI target is missing."""
        before = len(self.df)

        self.df = self.df.dropna(subset=["AQI"]).copy()

        removed = before - len(self.df)

        logger.info(
            "Removed %d records with missing AQI.", removed
        )

        return self.df

    def drop_unnecessary_columns(self):
        """Remove columns that should not be model features."""
        columns_to_drop = ["AQI_Bucket"]

        self.df = self.df.drop(
            columns=columns_to_drop,
            errors="ignore"
        )

        logger.info(
            "Dropped unnecessary columns: %s",
            columns_to_drop
        )

        return self.df

    def analyze_missingness_by_city(self):
        """Analyze pollutant missingness across cities."""
        columns = [
            "PM10", "NH3", "Toluene", "Xylene"
        ]

        city_missing = (
            self.df.groupby("City")[columns]
            .apply(lambda group: group.isnull().mean() * 100)
        )

        return city_missing.round(2)
    
    
    def drop_high_missing_features(self):
        """Remove features with excessive missingness."""
        columns_to_drop = ["Xylene"]

        self.df = self.df.drop(
            columns=columns_to_drop,
            errors="ignore"
        )

        logger.info(
            "Dropped high-missingness features: %s",
            columns_to_drop
        )

        return self.df

    def get_missing_report(self):
        """Generate an updated missing-value report."""
        missing = pd.DataFrame({
            "Missing_Count": self.df.isnull().sum(),
            "Missing_Percentage": (
                self.df.isnull().mean() * 100
            ).round(2)
        })

        return missing[missing["Missing_Count"] > 0].sort_values(
            by="Missing_Percentage",
            ascending=False
        )
        
    def split_data(self, test_size=0.20):
        """Split dataset chronologically into train and test sets."""

        if self.df["Date"].isnull().any():
            raise ValueError("Missing dates found.")

        unique_dates = sorted(self.df["Date"].unique())

        split_index = int(len(unique_dates) * (1 - test_size))
        split_date = unique_dates[split_index]

        train_df = self.df[
            self.df["Date"] < split_date
        ].copy()

        test_df = self.df[
            self.df["Date"] >= split_date
        ].copy()

        logger.info("Split date: %s", split_date)
        logger.info("Training shape: %s", train_df.shape)
        logger.info("Testing shape: %s", test_df.shape)

        return train_df, test_df

    def save_processed_data(self, train_df, test_df):
        """Save processed datasets."""

        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(output_dir / "train.csv", index=False)
        test_df.to_csv(output_dir / "test.csv", index=False)

        logger.info("Training and testing datasets saved.")

        

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    processor = DataPreprocessor(
        "data/raw/city_day.csv"
    )

    processor.load_data()
    print(processor.inspect_data())

    processor.remove_duplicates()
    processor.convert_date()

    processor.remove_missing_target()
    processor.drop_unnecessary_columns()

    print("\nMissingness by city:")
    
    print(processor.analyze_missingness_by_city())
    
    processor.drop_high_missing_features()

    print("\nFinal shape:", processor.df.shape)
    
    train_df, test_df = processor.split_data()

    processor.save_processed_data(train_df, test_df)
