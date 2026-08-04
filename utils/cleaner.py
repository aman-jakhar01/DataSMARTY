import pandas as pd


def remove_duplicates(df):
    return df.drop_duplicates()


def drop_columns(df, columns):
    return df.drop(columns=columns)


def fill_missing(df, column, method):

    if method == "Mean":
        df[column] = df[column].fillna(df[column].mean())

    elif method == "Median":
        df[column] = df[column].fillna(df[column].median())

    elif method == "Mode":
        df[column] = df[column].fillna(df[column].mode()[0])

    elif method == "Zero":
        df[column] = df[column].fillna(0)

    return df