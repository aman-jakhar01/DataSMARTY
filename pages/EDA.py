import streamlit as st
import pandas as pd
from utils.heatmap import correlation_heatmap
from utils.insights import generate_insights


from utils.visualizer import (
    histogram,
    box_plot,
    scatter_plot,
)

st.set_page_config(page_title="EDA", page_icon="📊", layout="wide")

st.title("📊 Exploratory Data Analysis")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Loaded Successfully ✅")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

    st.divider()

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if len(numeric_columns) == 0:
        st.error("No numeric columns found.")
        st.stop()

    st.sidebar.header("Chart Settings")

    chart = st.sidebar.selectbox(
    "Choose Chart",
    [
        "Histogram",
        "Box Plot",
        "Scatter Plot",
        "Correlation Heatmap"
    ]
)

    if chart == "Histogram":

        column = st.sidebar.selectbox(
            "Choose Column",
            numeric_columns
        )

        fig = histogram(df, column)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    elif chart == "Box Plot":

        column = st.sidebar.selectbox(
            "Choose Column",
            numeric_columns
        )

        fig = box_plot(df, column)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    elif chart == "Scatter Plot":

        x = st.sidebar.selectbox(
            "X Axis",
            numeric_columns
        )

        y = st.sidebar.selectbox(
            "Y Axis",
            numeric_columns,
            index=1 if len(numeric_columns) > 1 else 0
        )

        fig = scatter_plot(
            df,
            x,
            y
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
    elif chart == "Correlation Heatmap":
        fig = correlation_heatmap(df)
        st.plotly_chart(
            fig,
            use_container_width=True
        )
st.divider()

st.subheader("🧠 Dataset Insights")

insights = generate_insights(df)

for insight in insights:
    st.info(insight)
    