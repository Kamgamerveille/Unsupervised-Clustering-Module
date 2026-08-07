import logging

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


logger = logging.getLogger(__name__)


def plot_clusters(
    X,
    model,
    output_path="customer_clusters.png",
):
    """
    Create the final customer cluster visualization.
    """

    try:
        labels = model.predict(X)

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        scatter = ax.scatter(
            X["Annual_Income"],
            X["Spending_Score"],
            c=labels,
            alpha=0.7,
        )

        centers = model.cluster_centers_

        ax.scatter(
            centers[:, 0],
            centers[:, 1],
            marker="X",
            s=220,
            label="Centroids",
        )

        ax.set_title(
            "Mall Customer Segments"
        )

        ax.set_xlabel(
            "Annual Income"
        )

        ax.set_ylabel(
            "Spending Score"
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_path
        )

        plt.close(fig)

    except Exception as exc:
        logger.exception(
            "Cluster visualization failed."
        )

        raise RuntimeError(
            f"Unable to create cluster graph: {exc}"
        ) from exc


def plot_elbow_method(
    X,
    output_path="elbow_plot.png",
):
    """
    Create the Elbow Method chart for k=3 to 8.
    """

    try:
        k_values = range(3, 9)

        wcss = []

        for k in k_values:
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init="auto",
                random_state=42,
            )

            model.fit(X)

            wcss.append(
                model.inertia_
            )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            list(k_values),
            wcss,
            marker="o",
        )

        ax.set_title(
            "Elbow Method"
        )

        ax.set_xlabel(
            "Number of Clusters"
        )

        ax.set_ylabel(
            "WCSS"
        )

        ax.grid(True)

        fig.tight_layout()

        fig.savefig(
            output_path
        )

        plt.close(fig)

    except Exception as exc:
        logger.exception(
            "Elbow plot failed."
        )

        raise RuntimeError(
            f"Unable to create Elbow plot: {exc}"
        ) from exc


def plot_silhouette_scores(
    X,
    output_path="silhouette_plot.png",
):
    """
    Create the Silhouette Score chart for k=3 to 8.
    """

    try:
        k_values = range(3, 9)

        scores = []

        for k in k_values:
            model = KMeans(
                n_clusters=k,
                init="k-means++",
                n_init="auto",
                random_state=42,
            )

            labels = model.fit_predict(X)

            score = silhouette_score(
                X,
                labels,
            )

            scores.append(
                score
            )

        results = pd.DataFrame(
            {
                "Cluster": list(k_values),
                "Silhouette_Score": scores,
            }
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.plot(
            results["Cluster"],
            results["Silhouette_Score"],
            marker="o",
        )

        ax.set_title(
            "Silhouette Score"
        )

        ax.set_xlabel(
            "Number of Clusters"
        )

        ax.set_ylabel(
            "Silhouette Score"
        )

        fig.tight_layout()

        fig.savefig(
            output_path
        )

        plt.close(fig)

    except Exception as exc:
        logger.exception(
            "Silhouette plot failed."
        )

        raise RuntimeError(
            f"Unable to create Silhouette plot: {exc}"
        ) from exc