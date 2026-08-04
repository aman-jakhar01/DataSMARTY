import pandas as pd


def profile_dataset(df):

    profile = {}

    profile["rows"] = df.shape[0]
    profile["columns"] = df.shape[1]

    profile["missing_values"] = df.isnull().sum()

    profile["duplicate_rows"] = df.duplicated().sum()

    profile["numeric_columns"] = list(
        df.select_dtypes(include="number").columns
    )

    profile["categorical_columns"] = list(
        df.select_dtypes(include="object").columns
    )

    profile["datetime_columns"] = list(
        df.select_dtypes(include="datetime").columns
    )

    profile["memory_usage"] = (
        df.memory_usage(deep=True).sum() / 1024
    )

    profile["summary"] = df.describe()

    return profile