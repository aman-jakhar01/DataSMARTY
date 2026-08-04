import pandas as pd
import numpy as np


def generate_insights(df):

    insights = []

    # Dataset size
    insights.append(
        f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns."
    )

    # Missing values
    missing = df.isnull().sum().sum()

    if missing == 0:
        insights.append("No missing values detected.")
    else:
        insights.append(
            f"{missing} missing values detected."
        )

    # Duplicate rows
    duplicates = df.duplicated().sum()

    if duplicates == 0:
        insights.append("No duplicate rows found.")
    else:
        insights.append(
            f"{duplicates} duplicate rows found."
        )

    # Memory usage
    memory = df.memory_usage(deep=True).sum() / (1024 ** 2)

    insights.append(
        f"Memory usage: {memory:.2f} MB."
    )

    # Numeric columns
    numeric = len(
        df.select_dtypes(include="number").columns
    )

    insights.append(
        f"Numeric columns: {numeric}"
    )

    # Categorical columns
    categorical = len(
        df.select_dtypes(include="object").columns
    )

    insights.append(
        f"Categorical columns: {categorical}"
    )

    # Correlation
    corr = df.corr(numeric_only=True)

    if corr.shape[0] > 1:

        mask = np.eye(corr.shape[0], dtype=bool)
        corr = corr.mask(mask)

        stacked = corr.stack()

        max_pair = stacked.idxmax()
        min_pair = stacked.idxmin()

        insights.append(
        f"Highest positive correlation: {max_pair[0]} ↔ {max_pair[1]} ({stacked.max():.2f})"
        )

        insights.append(
        f"Highest negative correlation: {min_pair[0]} ↔ {min_pair[1]} ({stacked.min():.2f})"
        )
    return insights