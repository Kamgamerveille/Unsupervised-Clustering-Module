
# 👥 Mall Customer Segmentation Using K-Means

## Overview

This project applies unsupervised machine learning to segment mall customers according to their purchasing characteristics.

K-Means clustering is used to identify groups of customers based on:

- Annual Income
- Spending Score

The trained clustering model is integrated into an interactive Streamlit application.

## Machine Learning Task

**Type:** Unsupervised Learning - Clustering

**Algorithm:** K-Means

**Number of Clusters:** 5

## Objective

The objective is to identify customer groups that exhibit similar income and spending behavior.

Customer segmentation can help businesses better understand their customers and develop more targeted marketing strategies.

## Project Structure

Unsupervised_Clustering_Module/

- app.py
- main.py
- requirements.txt
- runtime.txt
- README.md
- .gitignore
- data/
    - raw/
    - processed/
- models/
    - KMeansModel.pkl
- src/
    - data/
        - make_dataset.py
    - features/
        - build_features.py
    - models/
        - train_model.py
        - predict_model.py
    - visualization/
        - visualize.py