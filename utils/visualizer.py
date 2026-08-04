import plotly.express as px


def histogram(df, column):
    fig = px.histogram(
        df,
        x=column,
        nbins=30,
        title=f"Distribution of {column}",
        color_discrete_sequence=["#4F46E5"]
    )

    fig.update_traces(
        marker=dict(
            line=dict(
                color="white",   # Border color
                width=2          # Border thickness
            )
        )
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        height=600,
        bargap=0.08,
        xaxis_title=column,
        yaxis_title="Count"
    )

    return fig


def box_plot(df, column):
    fig = px.box(
        df,
        y=column,
        title=f"Box Plot of {column}",
        color_discrete_sequence=["#10B981"]
    )

    fig.update_traces(
        marker=dict(
            size=6,
            line=dict(
                color="black",
                width=1
            )
        )
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        height=600,
        yaxis_title=column
    )

    return fig


def scatter_plot(df, x_column, y_column):
    fig = px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{x_column} vs {y_column}",
        color_discrete_sequence=["#EF4444"]
    )

    fig.update_traces(
        marker=dict(
            size=8,
            line=dict(
                color="black",
                width=1
            )
        )
    )

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        height=600,
        xaxis_title=x_column,
        yaxis_title=y_column
    )

    return fig