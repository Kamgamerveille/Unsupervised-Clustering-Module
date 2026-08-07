import logging
import pickle
from pathlib import Path


logger = logging.getLogger(__name__)


def load_model(
    model_path="models/KMeansModel.pkl",
):
    """
    Load the trained K-Means model.
    """

    try:
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        with model_path.open("rb") as file:
            model = pickle.load(file)

        return model

    except Exception as exc:
        logger.exception(
            "Model loading failed."
        )

        raise RuntimeError(
            f"Unable to load model: {exc}"
        ) from exc


def predict_cluster(
    model,
    input_data,
):
    """
    Predict which cluster a customer belongs to.
    """

    try:
        prediction = model.predict(
            input_data
        )

        return int(
            prediction[0]
        )

    except Exception as exc:
        logger.exception(
            "Cluster prediction failed."
        )

        raise RuntimeError(
            f"Unable to predict cluster: {exc}"
        ) from exc