import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)

from utils.automl import (
    detect_problem_type,
    preprocess_data,
    train_models,
    tune_best_model,
    cross_validate_model
)

from utils.report import (
    generate_pdf_report
)

st.set_page_config(
    page_title="AutoML",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AutoML")

st.write(
    """
Automatically detect the machine learning problem,
preprocess the dataset, train multiple models,
compare their performance, and select the best model.
"""
)

uploaded_file = st.file_uploader(
    "📂 Upload CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("✅ Dataset Loaded Successfully")

    st.subheader("📄 Dataset Preview")

    st.dataframe(
        df.head(),
        use_container_width=True
    )

    st.divider()

    target = st.selectbox(
        "🎯 Select Target Column",
        df.columns
    )

    if st.button("🚀 Run AutoML"):

        # ============================================
        # Detect Problem Type
        # ============================================

        problem_type = detect_problem_type(
            df,
            target
        )

        if problem_type == "Classification":

            st.success(
                "📊 Problem Type: Classification"
            )

        else:

            st.success(
                "📈 Problem Type: Regression"
            )

        # ============================================
        # Data Preprocessing
        # ============================================

        (
            preprocessor,
            X_train,
            X_test,
            y_train,
            y_test
        ) = preprocess_data(
            df,
            target
        )

        st.divider()

        st.subheader("📊 Data Preprocessing Summary")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Training Rows",
                len(X_train)
            )

        with col2:

            st.metric(
                "Testing Rows",
                len(X_test)
            )

        st.write("### 📌 Training Features")

        st.dataframe(
            X_train.head(),
            use_container_width=True
        )

        st.write("### 🎯 Training Target")

        st.dataframe(
            y_train.head(),
            use_container_width=True
        )

        st.write("### 🔢 Numeric Features")

        st.write(
            X_train.select_dtypes(
                include="number"
            ).columns.tolist()
        )

        st.write("### 📝 Categorical Features")

        st.write(
            X_train.select_dtypes(
                exclude="number"
            ).columns.tolist()
        )

        st.success(
            "✅ Data preprocessing completed successfully."
        )

        # ============================================
        # Model Training
        # ============================================

        st.divider()

        st.subheader("🤖 Training Machine Learning Models")
       
        results, best_model, best_score, y_test, predictions = train_models(
            preprocessor,
            X_train,
            X_test,
            y_train,
            y_test,
            problem_type
)
        best_model = tune_best_model(

            best_model,

            problem_type,

            X_train,

            y_train

)
        cv_scores = cross_validate_model(
            best_model,
            X_train,
            y_train
)
        st.success(
            "✅ Model Training Completed Successfully!"
        )

        # ============================================
        # UI Tabs
        # ============================================

        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "📊 Overview",
                "📈 Model Evaluation",
                "⭐ Feature Analysis",
                "🔮 Prediction",
                "📄 Reports"
            ]
        )

    with tab1:

        # ============================================
        # Cross Validation
        # ============================================

        st.divider()

        st.subheader("🔁 Cross Validation")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Mean CV Score",
                f"{cv_scores.mean():.4f}"
            )

        with col2:
            st.metric(
                "Standard Deviation",
                f"{cv_scores.std():.4f}"
            )

        cv_df = pd.DataFrame(
            {
                "Fold": [
                    "Fold 1",
                    "Fold 2",
                    "Fold 3",
                    "Fold 4",
                    "Fold 5"
                ],
                "Score": cv_scores
            }
        )

        st.dataframe(
            cv_df,
            use_container_width=True
        )
        # ============================================
        # Advanced Leaderboard
        # ============================================

        leaderboard = pd.DataFrame.from_dict(
            results,
            orient="index"
)

        leaderboard.reset_index(inplace=True)

        leaderboard.rename(
            columns={
                "index": "Model"
            },
            inplace=True
)

        if problem_type == "Classification":

            leaderboard = leaderboard.sort_values(
                by="Accuracy",
                ascending=False
            )

        else:

            leaderboard = leaderboard.sort_values(
            by="R² Score",
                ascending=False
            )

        leaderboard.reset_index(
            drop=True,
            inplace=True
        )

        leaderboard.index += 1
        leaderboard.index.name = "Rank"

        st.subheader("🏆 Model Leaderboard")

        st.dataframe(
            leaderboard,
            use_container_width=True
        )
        # ============================================
        # Performance Chart
        # ============================================

        st.divider()

        st.subheader("📊 Model Performance Comparison")

        chart_data = leaderboard.set_index("Model")

        if problem_type == "Classification":

            st.bar_chart(
                chart_data[
                [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1 Score"
                ]
            ]
        )
        

        else:

            st.bar_chart(
                chart_data[
                [
                    "R² Score",
                    "MAE",
                    "RMSE"
                ]
            ]
        
    )

        # ============================================
        # Best Model
        # ============================================

        best_model_name = leaderboard.iloc[0]["Model"]

        if problem_type == "Classification":
            best_score = leaderboard.iloc[0]["Accuracy"]
        else:
            best_score = leaderboard.iloc[0]["R² Score"]

        st.divider()

        st.subheader("🥇 Best Model")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                label="Best Model",
                value=best_model_name
            )

        with col2:

            if problem_type == "Classification":

                st.metric(
                    label="Accuracy",
                    value=f"{best_score:.4f}"
                )

            else:

                st.metric(
                    label="R² Score",
                    value=f"{best_score:.4f}"
                )

        st.success(
            f"🎉 {best_model_name} is the best-performing model."
        )

    with tab2:

            # ============================================
            # Confusion Matrix
        # ============================================

        if problem_type == "Classification":

            st.divider()
            st.subheader("📊 Confusion Matrix")

            from sklearn.metrics import confusion_matrix, classification_report

            cm = confusion_matrix(
                y_test,
                predictions
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={
                    "x": "Predicted",
                    "y": "Actual",
                    "color": "Count"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # ============================================
            # Classification Report
            # ============================================

            st.divider()
            st.subheader("📋 Classification Report")

            report = classification_report(
                y_test,
                predictions,
                output_dict=True
            )

            report_df = pd.DataFrame(report).transpose()

            st.dataframe(
                report_df,
                use_container_width=True
            )

    with tab3:

            # ============================================
            # Feature Importance
        # ============================================

        st.divider()
        st.subheader("⭐ Feature Importance")

        model = best_model.named_steps["model"]

        if hasattr(model, "feature_importances_"):

            feature_names = (
                best_model.named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance = model.feature_importances_

            importance_df = pd.DataFrame(
                {
                    "Feature": feature_names,
                    "Importance": importance
                }
            )

            importance_df = (
                importance_df
                .sort_values(
                    by="Importance",
                    ascending=False
                )
                .reset_index(drop=True)
            )

            st.dataframe(
                importance_df,
                use_container_width=True
            )

        else:

            st.info(
                "This model does not support Feature Importance."
            )
        # ============================================
        # ROC Curve
        # ============================================

        if problem_type == "Classification":

            model = best_model.named_steps["model"]

            if hasattr(model, "predict_proba"):

                st.divider()

                st.subheader("📈 ROC Curve")

                probabilities = best_model.predict_proba(
                    X_test
                )[:, 1]

                fpr, tpr, thresholds = roc_curve(
                    y_test,
                    probabilities
                )

                auc = roc_auc_score(
                    y_test,
                    probabilities
                )

                fig = px.line(
                    x=fpr,
                    y=tpr,
                    title=f"ROC Curve (AUC = {auc:.3f})",
                    labels={
                        "x": "False Positive Rate",
                        "y": "True Positive Rate"
                    }
                    )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.success(
                    f"ROC AUC Score : {auc:.3f}"
                )
        # ============================================
        # Actual vs Predicted
        # ============================================

        if problem_type == "Regression":

            st.divider()

            st.subheader("📈 Actual vs Predicted")

            actual_vs_predicted = pd.DataFrame(
                {
                    "Actual": y_test,
                    "Predicted": predictions
                }
            )

            fig = px.scatter(
                actual_vs_predicted,
                x="Actual",
                y="Predicted",
                title="Actual vs Predicted Values"
            )

            fig.add_shape(
                type="line",
                x0=actual_vs_predicted["Actual"].min(),
                y0=actual_vs_predicted["Actual"].min(),
                x1=actual_vs_predicted["Actual"].max(),
                y1=actual_vs_predicted["Actual"].max(),
                line=dict(
                    dash="dash"
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )
        # ============================================
        # Residual Plot
        # ============================================

        if problem_type == "Regression":

            st.divider()

            st.subheader("📉 Residual Plot")

            residuals = y_test - predictions

            residual_df = pd.DataFrame(
                {
                    "Predicted": predictions,
                    "Residual": residuals
                }
            )

            fig = px.scatter(
                residual_df,
                x="Predicted",
                y="Residual",
                title="Residual Plot"
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="red"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )
    with tab5:

            # ============================================
            # Save Best Model
        # ============================================

        os.makedirs(
            "models",
            exist_ok=True
        )

        model_path = os.path.join(
            "models",
            "best_model.pkl"
        )

        joblib.dump(
            best_model,
            model_path
        )

        st.success(
            "✅ Best model saved successfully!"
        )

        with open(
            model_path,
            "rb"
        ) as file:

            st.download_button(
                label="📥 Download Best Model",
                data=file,
                file_name="best_model.pkl",
                mime="application/octet-stream"
            )
        # ============================================
        # Generate PDF Report
        # ============================================

        pdf_path = generate_pdf_report(

            problem_type,

            best_model_name,

            best_score,

            leaderboard,

            df,

            cv_scores

)
        with open(
            pdf_path,
            "rb"
        ) as pdf_file:

            st.download_button(

                label="📄 Download PDF Report",

                data=pdf_file,

                file_name="AutoML_Report.pdf",

                mime="application/pdf"

            )
    with tab4:

            # ============================================
            # Predict on New Dataset
        # ============================================

        st.divider()

        st.subheader("🔮 Predict on New Dataset")

        prediction_file = st.file_uploader(
            "Upload a new CSV file for prediction",
            type=["csv"],
            key="prediction_file"
        )

        if prediction_file is not None:

            prediction_df = pd.read_csv(
                prediction_file
            )

            # ============================================
            # Validate Uploaded Dataset
            # ============================================

            expected_columns = X_train.columns.tolist()

            if target in prediction_df.columns:
                prediction_df = prediction_df.drop(
                    columns=[target]
                )

            missing_columns = list(
                set(expected_columns) - set(prediction_df.columns)
            )

            extra_columns = list(
                set(prediction_df.columns) - set(expected_columns)
            )

            if missing_columns:
                st.error(
                    f"❌ Missing Columns: {missing_columns}"
                )
                st.stop()

            if extra_columns:
                st.warning(
                    f"⚠️ Extra Columns Found: {extra_columns}"
                )
                prediction_df = prediction_df[
                    expected_columns
                ]

            st.write("### Uploaded Dataset")

            st.dataframe(
                prediction_df,
                use_container_width=True
            )

            predictions_new = best_model.predict(
                prediction_df
            )

            prediction_df["Prediction"] = predictions_new

            st.success(
                "Predictions generated successfully!"
            )

            st.dataframe(
                prediction_df,
                use_container_width=True
            )

            csv = prediction_df.to_csv(
                index=False
            )

            st.download_button(
                label="📥 Download Predictions",
                data=csv,
                file_name="predictions.csv",
                mime="text/csv"
            )
        st.balloons()