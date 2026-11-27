"""Main entry point for the modular Heart Disease ML pipeline."""

import argparse
import os
import joblib
import pandas as pd

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

OUTPUT_DIR = "outputs"
MODELS_DIR = "models"

DATA_FILE = os.path.join(OUTPUT_DIR, "prepared_data.joblib")
TRAINED_MODELS_FILE = os.path.join(MODELS_DIR, "trained_models.joblib")
TEST_RESULTS_FILE = os.path.join(OUTPUT_DIR, "test_predictions.csv")
COMPARISON_FILE = os.path.join(OUTPUT_DIR, "model_comparison.csv")
BEST_MODEL_FILE = os.path.join(MODELS_DIR, "best_heart_model.joblib")


def prepare_stage(data_path):
    """Load, clean, split, and preprocess the dataset."""

    print("\n=== PREPARING DATA ===")

    data = prepare_data(data_path)

    X_train, X_test, y_train, y_test, preprocessor, feature_names = data

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    joblib.dump(data, DATA_FILE)

    print(f"Prepared data saved to: {DATA_FILE}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")


def train_stage():
    """Train and save the three machine learning models."""

    print("\n=== TRAINING MODELS ===")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Prepared data not found. Run --prepare_data first.")

    data = joblib.load(DATA_FILE)
    X_train, X_test, y_train, y_test, preprocessor, feature_names = data

    models, best_params = train_model(X_train, y_train)

    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(
        {"models": models, "best_params": best_params},
        TRAINED_MODELS_FILE,
    )

    print("\nBest hyperparameters:")
    for name, params in best_params.items():
        print(f"{name}: {params}")

    print(f"\nTrained models saved to: {TRAINED_MODELS_FILE}")


def test_stage():
    """Generate predictions on the test dataset."""

    print("\n=== TESTING MODELS ===")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Run --prepare_data first.")

    if not os.path.exists(TRAINED_MODELS_FILE):
        raise FileNotFoundError("Run --train_model first.")

    data = joblib.load(DATA_FILE)
    X_train, X_test, y_train, y_test, preprocessor, feature_names = data

    trained_data = joblib.load(TRAINED_MODELS_FILE)
    models = trained_data["models"]

    predictions = pd.DataFrame({"Actual": y_test.reset_index(drop=True)})

    for name, model in models.items():
        predictions[name + "_Prediction"] = model.predict(X_test)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    predictions.to_csv(TEST_RESULTS_FILE, index=False)

    print(predictions.head())
    print(f"\nTest predictions saved to: {TEST_RESULTS_FILE}")


def evaluate_stage():
    """Calculate evaluation metrics and save the best model."""

    print("\n=== EVALUATING MODELS ===")

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError("Run --prepare_data first.")

    if not os.path.exists(TRAINED_MODELS_FILE):
        raise FileNotFoundError("Run --train_model first.")

    data = joblib.load(DATA_FILE)
    X_train, X_test, y_train, y_test, preprocessor, feature_names = data

    trained_data = joblib.load(TRAINED_MODELS_FILE)
    models = trained_data["models"]

    results = evaluate_model(models, X_test, y_test)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results.to_csv(COMPARISON_FILE, index=False)

    best_row = results.loc[results["Accuracy"].idxmax()]
    best_name = best_row["Model"]
    best_model = models[best_name]

    print(f"\nBest model: {best_name}")
    print(f"Test accuracy: {best_row['Accuracy']:.4f}")

    save_model(
        best_model,
        preprocessor,
        BEST_MODEL_FILE,
        feature_names,
    )

    print(f"Comparison saved to: {COMPARISON_FILE}")


def predict_stage():
    """Load the selected model and predict for a sample patient."""

    print("\n=== MAKING A PREDICTION ===")

    if not os.path.exists(BEST_MODEL_FILE):
        raise FileNotFoundError("Best model not found. Run --evaluate_model first.")

    saved = load_model(BEST_MODEL_FILE)

    # Example patient: replace these values to test another patient.
    patient = pd.DataFrame(
        [
            {
                "age": 63,
                "sex": 1,
                "cp": 3,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 0,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 0,
                "ca": 0,
                "thal": 1,
            }
        ]
    )

    patient_processed = saved["preprocessor"].transform(patient)
    prediction = saved["model"].predict(patient_processed)[0]

    print("Prediction:", prediction)

    if prediction == 1:
        print("Result: Heart disease predicted.")
    else:
        print("Result: No heart disease predicted.")

    print("This is a demonstration, not a medical diagnosis.")


def main():
    parser = argparse.ArgumentParser(
        description="Heart Disease Prediction - Modular ML Pipeline"
    )

    parser.add_argument("--data", default="heart.csv")

    stages = parser.add_mutually_exclusive_group(required=True)

    stages.add_argument("--prepare_data", action="store_true")
    stages.add_argument("--train_model", action="store_true")
    stages.add_argument("--test_model", action="store_true")
    stages.add_argument("--evaluate_model", action="store_true")
    stages.add_argument("--predict", action="store_true")
    stages.add_argument("--all", action="store_true")

    args = parser.parse_args()

    if args.prepare_data:
        prepare_stage(args.data)

    elif args.train_model:
        train_stage()

    elif args.test_model:
        test_stage()

    elif args.evaluate_model:
        evaluate_stage()

    elif args.predict:
        predict_stage()

    elif args.all:
        prepare_stage(args.data)
        train_stage()
        test_stage()
        evaluate_stage()
        predict_stage()

    print("\n=== EXECUTION COMPLETED ===")


if __name__ == "__main__":
    main()
