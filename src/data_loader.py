import pandas as pd
from pathlib import Path
from src.visualization import AirQualityVisualizer


class AirQualityDataLoader:

    def __init__(self, file_path):
        self.file_path = Path(file_path)
        self.data = None

    def load_data(self):
        """Load the CSV dataset."""

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        self.data = pd.read_csv(self.file_path)

        print("Dataset loaded successfully!")

        return self.data

    def inspect_data(self):
        """Display basic dataset information."""

        if self.data is None:
            raise ValueError("Load the dataset first.")

        print("\n--- Dataset Shape ---")
        print(self.data.shape)

        print("\n--- First Five Records ---")
        print(self.data.head())

        print("\n--- Column Information ---")
        self.data.info()

        print("\n--- Missing Values ---")
        print(self.data.isnull().sum())

        print("\n--- Duplicate Records ---")
        print(self.data.duplicated().sum())

        print("\n--- Statistical Summary ---")
        print(self.data.describe())


if __name__ == "__main__":
    from src.data_loader import AirQualityDataLoader

    loader = AirQualityDataLoader("data/raw/city_day.csv")
    data = loader.load_data()

    # Missing value analysis
    missing = data.isnull().sum()
    missing_percentage = data.isnull().mean() * 100

    missing_summary = pd.DataFrame({
        "Missing_Count": missing,
        "Missing_Percentage": missing_percentage
    })

    print(missing_summary.sort_values(
        by="Missing_Percentage",
        ascending=False
    ))

    visualizer = AirQualityVisualizer(data)
    # Existing plotting calls...
