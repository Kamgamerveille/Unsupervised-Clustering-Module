import logging

from src.data.make_dataset import (
    load_and_clean_data,
)

from src.features.build_features import (
    build_features,
)

from src.models.train_model import (
    train_kmeans_model,
)

from src.visualization.visualize import (
    plot_clusters,
    plot_elbow_method,
    plot_silhouette_scores,
)


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s - %(name)s - "
        "%(levelname)s - %(message)s"
    ),
)


logger = logging.getLogger(__name__)


def main():
    """
    Run the complete clustering pipeline.
    """

    try:
        print(
            "\nStarting Mall Customer "
            "Clustering Project..."
        )

        # Load data
        df = load_and_clean_data(
            "data/raw/mall_customers.csv"
        )

        # Build features
        X = build_features(
            df
        )

        # Train final model
        model, silhouette = (
            train_kmeans_model(
                X
            )
        )

        # Create graphs
        plot_clusters(
            X,
            model,
        )

        plot_elbow_method(
            X
        )

        plot_silhouette_scores(
            X
        )

        print(
            "\nClustering completed successfully."
        )

        print(
            f"Number of clusters: "
            f"{model.n_clusters}"
        )

        print(
            f"Silhouette Score: "
            f"{silhouette:.4f}"
        )

        print(
            "\nGenerated files:"
        )

        print(
            "models/KMeansModel.pkl"
        )

        print(
            "customer_clusters.png"
        )

        print(
            "elbow_plot.png"
        )

        print(
            "silhouette_plot.png"
        )

    except Exception as exc:
        logger.exception(
            "Clustering pipeline failed."
        )

        print(
            f"Pipeline error: {exc}"
        )


if __name__ == "__main__":
    main()