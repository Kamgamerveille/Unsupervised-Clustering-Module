import logging
from pathlib import Path


logger = logging.getLogger(__name__)


FEATURE_COLUMNS = [
    "Annual_Income",
    "Spending_Score",
]


def build_features(
    df,
    output_path=(
        "data/processed/"
        "Processed_Mall_Customers.csv"
    ),
):
    """
    Select the features used by the K-Means model.
    """

    try:
        missing_columns = [
            column
            for column in FEATURE_COLUMNS
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing required features: "
                + ", ".join(missing_columns)
            )

        X = df[FEATURE_COLUMNS].copy()

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        X.to_csv(
            output_path,
            index=False,
        )

        logger.info(
            "Processed dataset saved to %s",
            output_path,
        )

        return X

    except Exception as exc:
        logger.exception(
            "Feature preparation failed."
        )

        raise RuntimeError(
            f"Unable to build features: {exc}"
        ) from exc