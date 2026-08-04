<p align="center">
  <img src="assets/banner.png" width="100%">
</p>

<h1 align="center">🤖 DataSMARTY</h1>

<p align="center">
An Intelligent AutoML Platform built with Python, Streamlit and Scikit-learn.
</p>


> **Intelligent AutoML Platform built with Python, Streamlit and
> Scikit-learn**

DataSMARTY automates the end-to-end machine learning workflow. Upload a
CSV dataset, choose the target column, and let the application
preprocess data, train multiple models, compare performance, and
generate predictions without writing ML code.

------------------------------------------------------------------------
<p align="center">

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Latest-red)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![License](https://img.shields.io/badge/License-MIT-green)

</p>
## ✨ Features

### 📂 Data Processing

-   Upload CSV datasets
-   Automatic problem type detection (Classification / Regression)
-   Missing value handling
-   One-Hot Encoding
-   Train/Test split

### 🤖 AutoML

-   Multiple ML models
-   Automatic best model selection
-   Hyperparameter tuning
-   Cross Validation

### 📊 Evaluation

**Classification** - Accuracy - Precision - Recall - F1 Score -
Confusion Matrix - Classification Report - ROC Curve

**Regression** - R² Score - MAE - RMSE - Actual vs Predicted Plot -
Residual Plot

### ⭐ Explainability

-   Feature Importance

### 📄 Export

-   Generate PDF report
-   Download trained model (.pkl)
-   Predict on new datasets

------------------------------------------------------------------------

# 🛠️ Tech Stack

-   Python
-   Streamlit
-   Pandas
-   NumPy
-   Scikit-learn
-   Plotly
-   Joblib
-   ReportLab

------------------------------------------------------------------------

# 📁 Project Structure

``` text
DataSMARTY/
│
├── Home.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── pages/
│   └── 1_AutoML.py
│
├── utils/
│   ├── automl.py
│   ├── report.py
│   └── __init__.py
│
├── assets/
│   ├── banner.png
│   └── screenshots/
│
├── datasets/
├── models/
├── reports/
└── .streamlit/
```

------------------------------------------------------------------------

# 🚀 Installation

``` bash
git clone https://github.com/aman-jakhar01/DataSMARTY.git
cd DataSMARTY
pip install -r requirements.txt
streamlit run app.py
```

------------------------------------------------------------------------

# 📸 Screenshots

## 🏠 Home Page

The landing page of DataSMARTY that introduces the platform and its capabilities.

<p align="center">
  <img src="assets/screenshots/home.png" alt="Home Page" width="900">
</p>

---

## 🤖 AutoML Dashboard

Upload a dataset, select the target column, configure the workflow, and train multiple machine learning models.

<p align="center">
  <img src="assets/screenshots/automl.png" alt="AutoML Dashboard" width="900">
</p>

---

## 🏆 Model Leaderboard

Compare the performance of all trained models and automatically identify the best-performing model.

<p align="center">
  <img src="assets/screenshots/leaderboard.png" alt="Model Leaderboard" width="900">
</p>

---

## 📊 Model Evaluation

Visualizations such as the Confusion Matrix, ROC Curve, Residual Plot, or Actual vs Predicted help evaluate model performance.

<p align="center">
  <img src="assets/screenshots/evaluation.png" alt="Model Evaluation" width="900">
</p>

---

## ⭐ Feature Importance

Understand which features contribute the most to the model's predictions.

<p align="center">
  <img src="assets/screenshots/feature_importance.png" alt="Feature Importance" width="900">
</p>

---


------------------------------------------------------------------------

# 🔄 Workflow

``` text
Upload Dataset
      │
      ▼
Problem Detection
      │
      ▼
Data Preprocessing
      │
      ▼
Train Multiple Models
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Cross Validation
      │
      ▼
Model Evaluation
      │
      ▼
Prediction
      │
      ▼
Download Model & PDF Report
```

------------------------------------------------------------------------

# 🚀 Future Improvements

-   More ML algorithms
-   Time-series forecasting
-   Deep learning models
-   Additional explainability methods
-   Cloud deployment

------------------------------------------------------------------------

# 👨‍💻 Author

**Aman Jakhar**

Data Science • Machine Learning • AI

------------------------------------------------------------------------

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.
