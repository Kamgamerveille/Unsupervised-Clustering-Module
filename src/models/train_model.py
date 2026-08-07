import logging
import pickle
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


logger = logging.getLogger(__name__)


def train_kmeans_model(
    X,
    model_path="models/KMeansModel.pkl",
):
    """
    Train and save the final K-Means model.
    """

    try:
        if X.empty:
            raise ValueError(
                "Training data is empty."
            )

        model = KMeans(
            n_clusters=5,
            init="k-means++",
            n_init="auto",
            random_state=42,
        )

        labels = model.fit_predict(X)

        silhouette = silhouette_score(
            X,
            labels,
        )

        model_path = Path(model_path)

        model_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with model_path.open("wb") as file:
            pickle.dump(
                model,
                file,
            )

        logger.info(
            "K-Means model saved to %s",
            model_path,
        )

        logger.info(
            "Silhouette Score: %.4f",
            silhouette,
        )

        return model, silhouette

    except Exception as exc:
        logger.exception(
            "K-Means training failed."
        )

        raise RuntimeError(
            f"Unable to train K-Means model: {exc}"
        ) from exc