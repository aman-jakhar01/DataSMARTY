import streamlit as st

from utils.loader import load_csv
from utils.profiler import profile_dataset


def upload_page():

    st.header("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        df = load_csv(uploaded_file)

        profile = profile_dataset(df)

        st.success("Dataset uploaded!")

        st.dataframe(df.head())

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Rows", profile["rows"])

        with col2:
            st.metric("Columns", profile["columns"])

        st.write("Missing Values")
        st.write(profile["missing_values"])

        st.write("Duplicate Rows")
        st.write(profile["duplicate_rows"])

        st.write("Numeric Columns")
        st.write(profile["numeric_columns"])

        st.write("Categorical Columns")
        st.write(profile["categorical_columns"])

        st.write("Memory Usage (KB)")
        st.write(round(profile["memory_usage"], 2))

        st.write("Statistical Summary")

        st.dataframe(profile["summary"])
        st.write("Statistical Summary")

        st.dataframe(profile["summary"])


# ===========================
# Run Page
# ===========================

upload_page()