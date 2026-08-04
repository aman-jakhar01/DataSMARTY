print("Loaded automl:", __file__)
import pandas as pd
from sklearn import pipeline
from sklearn.model_selection import RandomizedSearchCV

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report
)




def detect_problem_type(df, target):

    target_column = df[target]

    # If target is text
    if target_column.dtype == "object":
        return "Classification"

    # Numeric target
    unique_values = target_column.nunique()

    # Few unique values → Classification
    if unique_values <= 10:
        return "Classification"

    # Otherwise
    return "Regression"


def preprocess_data(df, target):

    # Remove rows where target is missing
    df = df.dropna(subset=[target])

    # Features
    X = df.drop(columns=[target])

    # Target
    y = df[target]

    # Numeric columns
    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    # Categorical columns
    categorical_features = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Numeric preprocessing
    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="mean")
            )
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return (
        preprocessor,
        X_train,
        X_test,
        y_train,
        y_test
    )


def train_models(
    preprocessor,
    X_train,
    X_test,
    y_train,
    y_test,
    problem_type
):

    results = {}

    best_model = None
    best_score = float("-inf")
    best_predictions = None

    if problem_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42)
        }

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(random_state=42)
        }

    for name, model in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        if problem_type == "Classification":

            accuracy = accuracy_score(
                y_test,
                predictions
        )

            precision = precision_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
        )

            recall = recall_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
        )

            f1 = f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
        )

            score = accuracy

            results[name] = {
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1 Score": f1,
                "Score": accuracy
            }

        else:

            r2 = r2_score(
                y_test,
                predictions
            )

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = mean_squared_error(
                y_test,
                predictions,
                squared=False
            )

            score = r2

            results[name] = {
                "R² Score": r2,
                "MAE": mae,
                "RMSE": rmse,
                "Score": r2
        }

        if score > best_score:

            best_score = score
            best_model = pipeline
            best_predictions = predictions
    print("RESULTS INSIDE train_models")
    print(results)
    return (
        results,
        best_model,
        best_score,
        y_test,
        best_predictions
    )

# ============================================
# Hyperparameter Tuning
# ============================================

def tune_best_model(
    best_model,
    problem_type,
    X_train,
    y_train
):

    model = best_model.named_steps["model"]

    if problem_type == "Classification":

        if model.__class__.__name__ == "RandomForestClassifier":

            param_grid = {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 10, 20, 30],
                "model__min_samples_split": [2, 5, 10]
            }

        else:
            return best_model

    else:

        if model.__class__.__name__ == "RandomForestRegressor":

            param_grid = {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 10, 20, 30],
                "model__min_samples_split": [2, 5, 10]
            }

        else:
            return best_model

    search = RandomizedSearchCV(
        estimator=best_model,
        param_distributions=param_grid,
        n_iter=10,
        cv=5,
        random_state=42,
        n_jobs=-1
    )

    search.fit(
        X_train,
        y_train
    )

    return search.best_estimator_


# ============================================
# Cross Validation
# ============================================

def cross_validate_model(
    best_model,
    X_train,
    y_train
):

    scores = cross_val_score(
        estimator=best_model,
        X=X_train,
        y=y_train,
        cv=5
    )

    return scores