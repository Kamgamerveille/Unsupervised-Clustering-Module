import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


def load_and_clean_data(data_path):
    """
    Load and clean the Mall Customers dataset.
    """

    try:
        data_path = Path(data_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}"
            )

        df = pd.read_csv(data_path)

        if df.empty:
            raise ValueError("Dataset is empty.")

        required_columns = [
            "Customer_ID",
            "Gender",
            "Age",
            "Annual_Income",
            "Spending_Score",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing columns: "
                + ", ".join(missing_columns)
            )

        # Remove duplicates
        df = df.drop_duplicates()

        # Fill missing numerical values
        numeric_columns = [
            "Age",
            "Annual_Income",
            "Spending_Score",
        ]

        for column in numeric_columns:
            if df[column].isnull().any():
                df[column] = df[column].fillna(
                    df[column].median()
                )

        # Fill missing Gender values
        if df["Gender"].isnull().any():
            df["Gender"] = df["Gender"].fillna(
                df["Gender"].mode()[0]
            )

        logger.info(
            "Dataset loaded successfully with shape %s",
            df.shape,
        )

        return df

    except Exception as exc:
        logger.exception("Dataset loading failed.")

        raise RuntimeError(
            f"Unable to load dataset: {exc}"
        ) from exc