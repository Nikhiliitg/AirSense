import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


class AirQualityVisualizer:

    def __init__(self, data, output_dir="results/figures"):

        self.data = data.copy()
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        sns.set_theme(style="whitegrid")

    def save_plot(self, filename):

        plt.tight_layout()

        plt.savefig(
            self.output_dir / filename,
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
        plt.close()

    def plot_missing_values(self):

        missing = (
            self.data.isnull()
            .sum()
            .sort_values(ascending=False)
        )

        missing = missing[missing > 0]

        plt.figure(figsize=(12, 6))

        sns.barplot(
            x=missing.index,
            y=missing.values
        )

        plt.title("Missing Values by Column")
        plt.xlabel("Columns")
        plt.ylabel("Missing Count")
        plt.xticks(rotation=45)

        self.save_plot("missing_values.png")

    def plot_aqi_distribution(self):

        aqi_data = self.data["AQI"].dropna()

        plt.figure(figsize=(10, 5))

        sns.histplot(
            aqi_data,
            bins=40,
            kde=True
        )

        plt.title("AQI Distribution")
        plt.xlabel("AQI")
        plt.ylabel("Frequency")

        self.save_plot("aqi_distribution.png")

    def plot_aqi_categories(self):

        category_counts = self.data["AQI_Bucket"].value_counts()

        plt.figure(figsize=(10, 5))

        sns.barplot(
            x=category_counts.index,
            y=category_counts.values
        )

        plt.title("Distribution of AQI Categories")
        plt.xlabel("AQI Category")
        plt.ylabel("Number of Records")
        plt.xticks(rotation=30)

        self.save_plot("aqi_categories.png")

    def plot_city_average_aqi(self):

        city_aqi = (
            self.data.dropna(subset=["AQI"])
            .groupby("City")["AQI"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )

        plt.figure(figsize=(12, 6))

        sns.barplot(
            x=city_aqi.index,
            y=city_aqi.values
        )

        plt.title("Top 10 Cities by Average AQI")
        plt.xlabel("City")
        plt.ylabel("Average AQI")
        plt.xticks(rotation=45)

        self.save_plot("city_average_aqi.png")

    def plot_correlation(self):

        numeric_data = self.data.select_dtypes(
            include="number"
        )

        correlation = numeric_data.corr()

        plt.figure(figsize=(13, 9))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            linewidths=0.5
        )

        plt.title("Pollutant and AQI Correlation Heatmap")

        self.save_plot("correlation_heatmap.png")


if __name__ == "__main__":

    from src.data_loader import AirQualityDataLoader

    loader = AirQualityDataLoader("data/raw/city_day.csv")
    data = loader.load_data()

    visualizer = AirQualityVisualizer(data)

    visualizer.plot_missing_values()
    visualizer.plot_aqi_distribution()
    visualizer.plot_aqi_categories()
    visualizer.plot_city_average_aqi()
    visualizer.plot_correlation()

    print("\nEDA visualizations completed!")
