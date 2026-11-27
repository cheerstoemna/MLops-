# Heart Disease Prediction – ML Pipeline Documentation

## 1. Project Overview

This project implements a Machine Learning pipeline to predict the presence of heart disease using patient data.

It uses three classification algorithms:
- Logistic Regression
- Random Forest
- K-Nearest Neighbors (KNN)

The objective is to modularize the machine learning workflow into reusable functions.

## 2. Dataset

The dataset is stored in `heart.csv`.

It contains:
- Input features: patient information such as age, sex, cholesterol, blood pressure, and maximum heart rate.
- Target: `target`
  - 0: No heart disease
  - 1: Heart disease

## 3. Pipeline Functions – model_pipeline.py

### Function 1: prepare_data()

**Purpose:** Load and prepare the dataset before training.

Steps performed:
1. Check that the CSV file exists.
2. Load the dataset using Pandas.
3. Verify that the target column exists.
4. Remove duplicate rows.
5. Check for missing values.
6. Separate the input features (X) from the target (y).
7. Split the dataset into training data (80%) and testing data (20%).
8. Scale numerical features using StandardScaler.
9. Encode categorical features using OneHotEncoder.
10. Fit the preprocessing transformer on training data and apply it to testing data.
11. Return the processed data, transformer, and feature names.

### Function 2: train_model()

**Purpose:** Train and tune the machine learning models.

Steps performed:
1. Import the training function from `train.py`.
2. Train Logistic Regression.
3. Train Random Forest.
4. Train K-Nearest Neighbors.
5. Use GridSearchCV with 5-fold cross-validation to find the best hyperparameters.
6. Return the trained models and their best parameters.

### Function 3: evaluate_model()

**Purpose:** Evaluate and compare the trained models.

Steps performed:
1. Generate predictions using each model.
2. Calculate prediction probabilities.
3. Calculate Accuracy.
4. Calculate Precision.
5. Calculate Recall.
6. Calculate F1-score.
7. Calculate ROC-AUC.
8. Store all metrics in a Pandas DataFrame.
9. Return the comparison results.

### Function 4: save_model()

**Purpose:** Save the selected trained model.

Steps performed:
1. Create the model directory if it does not exist.
2. Store the selected trained model.
3. Store the preprocessing transformer.
4. Store the feature names.
5. Save everything in a `.joblib` file using Joblib.

### Function 5: load_model()

**Purpose:** Load a previously saved model.

Steps performed:
1. Check that the model file exists.
2. Load the saved information using Joblib.
3. Retrieve the trained model, preprocessing transformer, and feature names.
4. Return the loaded information for future use.

## 4. Main Program – main.py

The `main.py` file coordinates the complete pipeline.

Execution order:

1. Read command-line arguments using argparse.
2. Call `prepare_data()` to load and preprocess the dataset.
3. Call `train_model()` to train and tune the three algorithms.
4. Call `evaluate_model()` to compare their performance.
5. Select the model with the highest test-set accuracy.
6. Save the comparison results in a CSV file.
7. Call `save_model()` to save the selected model and preprocessing transformer.
8. Call `load_model()` to verify that the saved model can be reloaded.

## 5. Execution

Run the complete pipeline:

```bash
python main.py --data heart.csv --output-dir outputs
```

Display the available command-line arguments:

```bash
python main.py --help
```

## 6. Results

The test-set results obtained during execution:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 85.25% |
| Random Forest | 78.69% |
| K-Nearest Neighbors | 83.61% |

The selected model was Logistic Regression, with an accuracy of 85.25%.

## 7. Generated Files

- `model_pipeline.py`: Reusable machine learning functions.
- `main.py`: Main program that coordinates the functions.
- `models/best_heart_model.joblib`: Saved model and preprocessing transformer.
- `outputs/model_comparison.csv`: Evaluation metrics for all three models.

## 8. Conclusion

The original machine learning workflow was reorganized into reusable functions. The main program executes the complete workflow through command-line arguments.

This modular structure makes the project easier to maintain, test, reuse, and extend.
