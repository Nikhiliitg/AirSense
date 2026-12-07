
import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelPreparer:

    def __init__(self, target="AQI"):
        self.target = target

    def prepare_data(self, df):
        """Separate input features and target."""

        df = df.copy()

        X = df.drop(
            columns=[self.target, "Date"]
        )

        y = df[self.target]

        # Encode categorical columns
        X = pd.get_dummies(
            X,
            columns=["City", "Season"],
            dtype=int
        )

        logger.info("Model preparation completed.")

        return X, y


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    data_dir = Path("data/processed")

    train_df = pd.read_csv(
        data_dir / "train_features.csv"
    )

    test_df = pd.read_csv(
        data_dir / "test_features.csv"
    )

    preparer = ModelPreparer()

    X_train, y_train = preparer.prepare_data(train_df)
    X_test, y_test = preparer.prepare_data(test_df)

    # Align test columns with training columns
    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)

    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
