import plotly.express as px


def correlation_heatmap(df):

    corr = df.corr(numeric_only=True)

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Correlation Heatmap"
    )

    fig.update_layout(
        height=700,
        title_x=0.5,
        template="plotly_white"
    )

    return fig