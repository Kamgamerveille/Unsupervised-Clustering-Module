import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.models.predict_model import (
    load_model,
    predict_cluster,
)


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# STREAMLIT PAGE
# ---------------------------------------------------------

st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="👥",
    layout="centered",
)

st.title("👥 Mall Customer Segmentation")

st.write(
    """
    Enter the customer's annual income and spending score
    to identify the customer segment using K-Means clustering.
    """
)


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

@st.cache_resource
def get_model():
    return load_model(
        "models/KMeansModel.pkl"
    )


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

@st.cache_data
def get_customer_data():

    processed_path = Path(
        "data/processed/Processed_Mall_Customers.csv"
    )

    raw_path = Path(
        "data/raw/mall_customers.csv"
    )

    if processed_path.exists():

        df = pd.read_csv(
            processed_path
        )

    elif raw_path.exists():

        df = pd.read_csv(
            raw_path
        )

    else:

        raise FileNotFoundError(
            "Customer dataset could not be found."
        )

    return df[
        [
            "Annual_Income",
            "Spending_Score",
        ]
    ]


# ---------------------------------------------------------
# LOAD APPLICATION FILES
# ---------------------------------------------------------

try:

    model = get_model()

    customer_data = get_customer_data()

except Exception as exc:

    logger.exception(
        "Application files could not be loaded."
    )

    st.error(
        "The model or dataset could not be loaded. "
        "Run `python main.py` first."
    )

    st.stop()


# ---------------------------------------------------------
# INPUT FORM
# ---------------------------------------------------------

with st.form("customer_form"):

    st.subheader("Customer Information")

    annual_income = st.number_input(
        "Annual Income (thousands)",
        min_value=0.0,
        max_value=200.0,
        value=50.0,
        step=1.0,
    )

    spending_score = st.slider(
        "Spending Score",
        min_value=1,
        max_value=100,
        value=50,
    )

    submitted = st.form_submit_button(
        "Find Customer Segment"
    )


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

if submitted:

    try:

        # Create customer record
        input_data = pd.DataFrame(
            {
                "Annual_Income": [
                    annual_income
                ],
                "Spending_Score": [
                    spending_score
                ],
            }
        )

        # Predict customer's cluster
        customer_cluster = predict_cluster(
            model,
            input_data,
        )


        # -------------------------------------------------
        # RESULT
        # -------------------------------------------------

        st.divider()

        st.subheader("Customer Segment")

        st.success(
            f"Customer belongs to Cluster "
            f"{customer_cluster + 1}"
        )


        col1, col2 = st.columns(2)

        col1.metric(
            "Annual Income",
            f"${annual_income:,.0f}K",
        )

        col2.metric(
            "Spending Score",
            spending_score,
        )


        # -------------------------------------------------
        # CUSTOMER POSITION VISUAL
        # -------------------------------------------------

        st.subheader("📍 Customer Position")

        st.write(
            """
            The chart shows the existing customers,
            the five cluster centroids, and the selected
            customer's current position.
            """
        )


        # Predict cluster for each existing customer
        existing_clusters = model.predict(
            customer_data
        )

        # Get the five centroids
        centroids = model.cluster_centers_


        fig, ax = plt.subplots(
            figsize=(9, 6)
        )


        # Existing customers
        scatter = ax.scatter(
            customer_data["Annual_Income"],
            customer_data["Spending_Score"],
            c=existing_clusters,
            alpha=0.45,
            s=45,
        )


        # Centroids
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker="X",
            s=280,
            linewidths=2,
            label="Centroids",
        )


        # Label every centroid
        for i, centroid in enumerate(
            centroids
        ):

            ax.annotate(
                f"Cluster {i + 1}",
                (
                    centroid[0],
                    centroid[1],
                ),
                xytext=(8, 8),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
            )


        # Selected customer
        ax.scatter(
            annual_income,
            spending_score,
            marker="*",
            s=400,
            linewidths=2,
            label="Selected Customer",
        )


        # Label selected customer
        ax.annotate(
            f"Customer\nCluster "
            f"{customer_cluster + 1}",
            (
                annual_income,
                spending_score,
            ),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
        )


        # Axis and title
        ax.set_title(
            "Customer Position in K-Means Clusters"
        )

        ax.set_xlabel(
            "Annual Income (thousands)"
        )

        ax.set_ylabel(
            "Spending Score"
        )

        ax.legend()

        ax.grid(
            alpha=0.2
        )

        fig.tight_layout()


        # Display chart
        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)


        st.caption(
            "Dots = Existing Customers | "
            "X = Cluster Centroids | "
            "★ = Selected Customer"
        )


        # -------------------------------------------------
        # SIMPLE INTERPRETATION
        # -------------------------------------------------

        st.info(
            f"""
            The selected customer has an annual income of
            ${annual_income:,.0f}K and a spending score of
            {spending_score}. The K-Means model assigns this
            customer to Cluster {customer_cluster + 1},
            based on the nearest cluster centroid.
            """
        )


    except Exception as exc:

        logger.exception(
            "Customer prediction failed."
        )

        st.error(
            f"Unable to identify customer segment: {exc}"
        )


# ---------------------------------------------------------
# MODEL ANALYSIS
# ---------------------------------------------------------

st.divider()

st.subheader("📊 Model Analysis")


# ---------------------------------------------------------
# ELBOW METHOD
# ---------------------------------------------------------

st.markdown("### Elbow Method")

elbow_path = Path(
    "elbow_plot.png"
)

if elbow_path.exists():

    st.image(
        str(elbow_path),
        caption=(
            "Elbow Method for Selecting "
            "the Number of Clusters"
        ),
        use_container_width=True,
    )

else:

    st.info(
        "Run `python main.py` "
        "to generate the Elbow graph."
    )


# ---------------------------------------------------------
# SILHOUETTE SCORE
# ---------------------------------------------------------

st.markdown("### Silhouette Score")

silhouette_path = Path(
    "silhouette_plot.png"
)

if silhouette_path.exists():

    st.image(
        str(silhouette_path),
        caption=(
            "Silhouette Score by "
            "Number of Clusters"
        ),
        use_container_width=True,
    )

else:

    st.info(
        "Run `python main.py` "
        "to generate the Silhouette graph."
    )