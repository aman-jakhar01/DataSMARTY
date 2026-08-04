import streamlit as st

st.set_page_config(
    page_title="DataSMARTY",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 DataSMARTY")

st.markdown(
    """
## Intelligent AutoML Platform

DataSMARTY is an automated Machine Learning platform that helps users build
machine learning models without writing code.

Upload a dataset, choose the target column, and let DataSMARTY automatically:

- 📊 Detect Classification or Regression
- 🧹 Preprocess Data
- 🤖 Train Multiple ML Models
- ⚙️ Hyperparameter Tuning
- 🔁 Cross Validation
- 📈 Compare Model Performance
- ⭐ Feature Importance
- 📉 ROC Curve & Residual Analysis
- 🔮 Predict on New Dataset
- 📄 Generate PDF Reports
- 💾 Download Trained Model

---

### 🚀 Supported Algorithms

#### Classification
- Logistic Regression
- Decision Tree
- Random Forest

#### Regression
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

---

### 📌 Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib
- ReportLab

---

### 👈 Use the left sidebar to open **AutoML** and start building models.
"""
)

st.success("✅ DataSMARTY is ready.")