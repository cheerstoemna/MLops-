
import mlflow
import mlflow.sklearn

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
)

# 1. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Heart Disease Prediction")

# 2. Prepare the dataset
X_train, X_test, y_train, y_test, preprocessor, feature_names = (
    prepare_data("heart.csv")
)

# 3. Train and tune all three models
models, best_params = train_model(X_train, y_train)

# 4. Evaluate the models
results = evaluate_model(models, X_test, y_test)

# 5. Track each model separately in MLflow
for model_name, model in models.items():

    print(f"\nLogging {model_name} to MLflow...")

    with mlflow.start_run(run_name=model_name):

        # Log the best hyperparameters
        params = best_params[model_name]

        for param_name, param_value in params.items():
            mlflow.log_param(param_name, str(param_value))

        # Log the model's evaluation metrics
        row = results[results["Model"] == model_name].iloc[0]

        for metric_name in [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC",
        ]:
            mlflow.log_metric(
                metric_name.lower().replace("-", "_"),
                float(row[metric_name])
            )

        # Log the trained Scikit-learn model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print(f"{model_name} logged successfully!")

print("\nAll experiments have been logged to MLflow!")
print("Run 'mlflow ui' to visualize your experiments.")
