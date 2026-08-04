import streamlit as st
import pandas as pd

from utils.cleaner import (
    remove_duplicates,
    drop_columns,
    fill_missing
)

st.title("🧹 Data Cleaning")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df)

    st.divider()

    if st.button("Remove Duplicate Rows"):

        df = remove_duplicates(df)

        st.success("Duplicate rows removed.")

        st.dataframe(df)

    st.divider()

    st.subheader("Fill Missing Values")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        column = st.selectbox(
            "Column",
            numeric_columns
        )

        method = st.selectbox(
            "Method",
            [
                "Mean",
                "Median",
                "Mode",
                "Zero"
            ]
        )

        if st.button("Fill Missing Values"):

            df = fill_missing(
                df,
                column,
                method
            )

            st.success("Missing values filled.")

            st.dataframe(df)

    st.divider()

    st.subheader("Drop Columns")

    columns = st.multiselect(
        "Choose Columns",
        df.columns
    )

    if st.button("Drop Selected Columns"):

        df = drop_columns(
            df,
            columns
        )

        st.success("Columns removed.")

        st.dataframe(df)

    st.divider()

    csv = df.to_csv(index=False)

    st.download_button(
        "📥 Download Clean Dataset",
        csv,
        "clean_dataset.csv",
        "text/csv"
    )