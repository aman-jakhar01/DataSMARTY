from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.lib.styles import (
    getSampleStyleSheet
)

from reportlab.lib.enums import TA_CENTER

from reportlab.lib import colors

from reportlab.lib.units import inch

from datetime import datetime


def generate_pdf_report(
    problem_type,
    best_model_name,
    best_score,
    leaderboard,
    df,
    cv_scores
):

    pdf = SimpleDocTemplate(
        "automl_report.pdf"
    )

    styles = getSampleStyleSheet()

    styles["Title"].alignment = TA_CENTER

    story = []

    # ============================================
    # Title
    # ============================================

    story.append(
        Paragraph(
            "DataSMARTY AutoML Report",
            styles["Title"]
        )
    )

    story.append(
        Spacer(1, 0.30 * inch)
    )

    # ============================================
    # Dataset Summary
    # ============================================

    story.append(
        Paragraph(
            "<b>Dataset Summary</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"Rows : {df.shape[0]}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"Columns : {df.shape[1]}",
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Problem Type
    # ============================================

    story.append(
        Paragraph(
            "<b>Problem Type</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            problem_type,
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Best Model
    # ============================================

    story.append(
        Paragraph(
            "<b>Best Model</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            best_model_name,
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Best Score
    # ============================================

    story.append(
        Paragraph(
            "<b>Best Score</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"{best_score:.4f}",
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Cross Validation
    # ============================================

    story.append(
        Paragraph(
            "<b>Cross Validation</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"Mean CV Score : {cv_scores.mean():.4f}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"Standard Deviation : {cv_scores.std():.4f}",
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Leaderboard
    # ============================================

    story.append(
        Paragraph(
            "<b>Model Leaderboard</b>",
            styles["Heading2"]
        )
    )

    metric = "Accuracy" if problem_type == "Classification" else "R² Score"
    table_data = [["Rank", "Model", metric]]

    leaderboard = leaderboard.reset_index(drop=True)

    for i, row in leaderboard.iterrows():

        table_data.append(
            [
                str(i + 1),
                row["Model"],
                f"{row[metric]:.4f}"
            ]
        )

    table = Table(table_data)

    table.setStyle(

        TableStyle(

            [

                ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),

                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

                ("GRID", (0, 0), (-1, -1), 1, colors.black),

                ("ALIGN", (0, 0), (-1, -1), "CENTER"),

                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

                ("BOTTOMPADDING", (0, 0), (-1, 0), 10),

                ("BACKGROUND", (0, 1), (-1, -1), colors.beige)

            ]

        )

    )

    story.append(table)

    story.append(
        Spacer(1, 0.30 * inch)
    )

    # ============================================
    # Generated Time
    # ============================================

    story.append(
        Paragraph(
            "<b>Generated On</b>",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            datetime.now().strftime(
                "%d %B %Y %I:%M %p"
            ),
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1, 0.20 * inch)
    )

    # ============================================
    # Footer
    # ============================================

    story.append(
        Paragraph(
            "Generated by DataSMARTY AutoML",
            styles["Italic"]
        )
    )

    pdf.build(story)

    return "automl_report.pdf"