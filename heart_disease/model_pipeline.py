"""Reusable functions for the heart disease ML pipeline."""

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


def prepare_data(filepath, test_size=0.2, random_state=42):
    """Load, validate, clean, split, and preprocess the dataset."""

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    df = pd.read_csv(filepath)

    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    df = df.drop_duplicates().reset_index(drop=True)

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values. Clean them first.")

    num_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    cat_features = ["cp", "restecg", "slope", "ca", "thal"]

    required = num_features + cat_features + ["sex", "fbs", "exang", "target"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                cat_features,
            ),
        ],
        remainder="passthrough",
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    cat_names = (
        preprocessor.named_transformers_["cat"]
        .get_feature_names_out(cat_features)
        .tolist()
    )

    feature_names = num_features + cat_names + ["sex", "fbs", "exang"]

    X_train_processed = pd.DataFrame(
        X_train_processed, columns=feature_names, index=X_train.index
    )
    X_test_processed = pd.DataFrame(
        X_test_processed, columns=feature_names, index=X_test.index
    )

    print(f"Training samples: {len(X_train_processed)}")
    print(f"Testing samples: {len(X_test_processed)}")
    print("Data preparation completed.")

    return (
        X_train_processed,
        X_test_processed,
        y_train,
        y_test,
        preprocessor,
        feature_names,
    )


def train_model(X_train, y_train, random_state=42):
    """Train and tune Logistic Regression, Random Forest, and KNN."""

    from train import train_and_tune_models

    models, best_params = train_and_tune_models(
        X_train, y_train, random_state=random_state
    )

    return models, best_params


def evaluate_model(models, X_test, y_test):
    """Evaluate every model and return a comparison DataFrame."""

    results = []

    for name, model in models.items():
        predictions = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)[:, 1]
        else:
            probabilities = model.decision_function(X_test)

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1-Score": f1_score(y_test, predictions, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
            }
        )

    results_df = pd.DataFrame(results)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    return results_df


def save_model(model, preprocessor, filepath, feature_names):
    """Save the trained model and preprocessing transformer."""

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
            "feature_names": feature_names,
        },
        filepath,
    )

    print(f"Model saved to: {filepath}")


def load_model(filepath):
    """Load a saved model and its preprocessing transformer."""

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Saved model not found: {filepath}")

    saved_data = joblib.load(filepath)
    print(f"Model loaded from: {filepath}")

    return saved_data
