# Heart Disease Prediction

This repository provides a small reproducible project for building, tuning, and evaluating machine learning models to predict heart disease from a standard clinical dataset.

The code includes data loading, preprocessing, model training (Logistic Regression, Random Forest, K-Nearest Neighbors), evaluation (metrics, confusion matrices, ROC curves), and an interactive Jupyter notebook that walks through the full experiment.

---

## Quick links

- Dataset (raw CSV used by the project): (https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
- Notebook (interactive): heart_disease_prediction.ipynb

---

## Project overview

The goal of this project is to demonstrate a simple machine learning pipeline for binary classification (presence vs absence of heart disease) using commonly available clinical features. The repository contains:

- Scripts for preprocessing, training, evaluation, and an end-to-end pipeline.
- A Jupyter notebook with exploratory data analysis (EDA) and reproducible steps.
- Visual outputs (saved to `outputs/`) including ROC curves, confusion matrices, and feature-importance plots.


## Files in this repository

- README.md — This file
- heart.csv — Dataset (CSV)
- heart_disease_prediction.ipynb — Jupyter notebook with step-by-step EDA and modeling
- preprocess.py — Data loading and preprocessing utilities
- train.py — Model training and hyperparameter tuning (GridSearchCV)
- evaluate.py — Model evaluation functions and plotting helpers
- run_pipeline.py — Intended end-to-end pipeline (download, preprocessing, training, evaluation)


## Requirements

Recommended Python version: 3.8+ (tested with 3.10/3.12)

Install the minimal dependencies:

pip install pandas numpy scikit-learn matplotlib seaborn

(If you prefer, create a virtual environment first.)


## How to run

Two recommended ways to run the project:

1) Jupyter notebook (recommended)

- Open `heart_disease_prediction.ipynb` in Jupyter or Colab:
  - Colab link: https://colab.research.google.com/github/GWTM505/Heart-Disease-Prediction/blob/main/heart_disease_prediction.ipynb
- The notebook contains EDA, deduplication analysis, preprocessing, model training/tuning, and visualizations. It is the easiest way to reproduce the results interactively.

2) Run the pipeline script (non-interactive)

- The repository includes `run_pipeline.py` which is intended to download the dataset, run EDA, preprocess, train, and evaluate models and save outputs under `outputs/`.

Usage:

python run_pipeline.py

Notes / potential fix when running the script:
- `run_pipeline.py` currently imports modules using `from src.preprocess import ...` and similar imports (`src.train`, `src.evaluate`). In this repository the helper scripts live at the repository root (e.g. `preprocess.py`, `train.py`, `evaluate.py`), so the `src.` prefix will raise ImportError unless you make one of the following adjustments:
  - Quick local fix: edit `run_pipeline.py` and replace the `src.` imports with direct imports: `from preprocess import load_data, get_data_summary, preprocess_pipeline` and `from train import train_and_tune_models` and `from evaluate import evaluate_models, plot_feature_importance`.
  - Or run Python with the repository added to PYTHONPATH and move the helper modules into a `src/` package directory (create `src/__init__.py` and move files to `src/`).


## Outputs

Running the notebook or pipeline will create an `outputs/` directory containing:

- target_distribution.png
- correlation_matrix.png
- roc_curves_comparison.png
- confusion_matrix_<model>.png (one per model)
- feature_importance_random_forest.png
- feature_importance_logistic_regression.png
- model_comparison_deduplicated.csv
- model_comparison_duplicated.csv

These files are created by the evaluation and EDA functions.


## Notes on deduplication and data leakage

- The dataset used here contains duplicate rows in the original CSV. The notebook and `preprocess.py` demonstrate deduplication and warn about potential data leakage when duplicates are kept before splitting.
- The pipeline runs both deduplicated and duplicated experiments to illustrate the effect on performance.


## Contributing

Contributions are welcome. Suggestions:

- Add a `requirements.txt` or `environment.yml` for reproducible environments.
- Convert helper scripts into a proper Python package (move files into `src/`, add a setup.cfg/pyproject.toml) so `run_pipeline.py` imports work without modification.
- Add unit tests for preprocessing and model training steps.


## License

This repository does not include a license file. If you intend to share or reuse the code publicly, consider adding an open-source license (for example MIT or Apache-2.0).


## Contact

If you have questions or need help reproducing the results, open an issue in this repository.




# Workshop 3 — Building an ML Pipeline with Prefect
## Heart Disease Prediction Project

### 1. Project Preparation

The first step was to prepare the project environment and organize the files.

**Project location:**
```bash
cd ~/ml_project/heart_disease
```

**Activate the Python virtual environment:**
```bash
source ../venv/bin/activate
```

This ensures that all project dependencies and commands run inside the project's virtual environment.

### 2. Installing Prefect

Prefect was installed to orchestrate and automate the machine learning workflow.

```bash
pip install prefect
```

Verify the installation:

```bash
python -c "import prefect; print(prefect.__version__)"
```

Other tools used in the pipeline include:

- Black: code formatting.
- Flake8: code quality and style checking.
- Bandit: security analysis.
- Pytest: automated testing.

### 3. Preparing the Project Dependencies

A `requirements.txt` file was used to manage the project's Python dependencies.

The dependencies can be installed using:

```bash
pip install -r requirements.txt
```

The pipeline also installs the development tools required for formatting, quality checks, security checks, and testing.

### 4. Creating the Automated Tests

A `tests` directory was created, containing `test_data.py`.

Two basic tests were implemented:

1. Verify that the `heart.csv` dataset exists.
2. Verify that the dataset is not empty and contains columns.

The tests use Pytest.

Run the tests with:

```bash
pytest -v
```

### 5. Creating the Prefect Pipeline

A new file named `pipeline_prefect.py` was created.

It defines the tasks and flows responsible for executing the machine learning workflow.

**Main pipeline tasks:**

| Task | Purpose |
|---|---|
| Install dependencies | Install the required Python packages |
| Code formatting | Check formatting using Black |
| Code quality | Analyze code using Flake8 |
| Security analysis | Scan the source code using Bandit |
| Run tests | Execute automated tests using Pytest |
| Data preparation | Prepare and preprocess the heart disease dataset |
| Model training | Train and save the machine learning models |
| Model evaluation | Evaluate model performance |
| Prediction | Generate a prediction using the trained model |
| Cleaning | Remove temporary files and caches |
| API | Provide the API pipeline entry point |

The pipeline uses Prefect's `@task` and `@flow` decorators to organize the workflow.

### 6. Defining the Pipeline Flows

Several flows were created to allow different parts of the project to run independently.

The main flows are:

- `all_flow`: executes the complete machine learning workflow.
- `install_flow`: installs the dependencies.
- `train_flow`: executes the training workflow.
- `prepare_flow`: prepares the dataset.
- `evaluate_flow`: evaluates the trained models.
- `predict_flow`: performs prediction.
- `test_flow`: executes the automated tests.
- `clean_flow`: cleans temporary files.
- `api_flow`: provides the API workflow entry point.

A command-line interface was also configured to select which flow to execute.

**Example:**

```bash
python pipeline_prefect.py --flow all
```

Other available flows can be executed using:

```bash
python pipeline_prefect.py --flow install
python pipeline_prefect.py --flow prepare
python pipeline_prefect.py --flow train
python pipeline_prefect.py --flow evaluate
python pipeline_prefect.py --flow predict
python pipeline_prefect.py --flow test
python pipeline_prefect.py --flow clean
python pipeline_prefect.py --flow api
```

### 7. Code Quality and Security Verification

Before executing the machine learning workflow, the source code was checked using several tools.

**Black — formatting verification:**

```bash
python -m black --check main.py model_pipeline.py preprocess.py train.py evaluate.py
```

**Flake8 — code quality verification:**

```bash
python -m flake8 --exclude=venv,.venv,__pycache__ main.py model_pipeline.py preprocess.py train.py evaluate.py
```

The `.flake8` configuration file was created with:

```ini
[flake8]
max-line-length = 88
exclude = venv,.venv,__pycache__
```

**Bandit — security verification:**

```bash
python -m bandit main.py model_pipeline.py preprocess.py train.py evaluate.py
```

These checks were integrated into the Prefect workflow.

### 8. Executing the Complete Pipeline

The complete workflow was executed using:

```bash
python pipeline_prefect.py --flow all
```

This command executes the tasks in the defined order:

1. Install dependencies.
2. Check code formatting.
3. Check code quality.
4. Perform security analysis.
5. Run automated tests.
6. Prepare the dataset.
7. Train the machine learning models.
8. Evaluate model performance.
9. Generate a prediction.

The trained models and generated outputs are saved in the project's `models` and `outputs` directories.

### 9. Starting the Prefect Server

Prefect's server provides the dashboard used to monitor pipeline executions.

Start the server in a dedicated terminal:

```bash
cd ~/ml_project/heart_disease
source ../venv/bin/activate
prefect server start
```

The Prefect dashboard is available at:

**http://localhost:4200**

The dashboard allows us to monitor flow runs, task runs, deployments, and execution logs.

### 10. Configuring Prefect Deployments

A second file named `deploiement_prefect.py` was created.

It imports the main flows and uses Prefect's `serve()` function to publish the deployments.

The two deployments are:

- `ml-pipeline-all`: complete machine learning pipeline.
- `ml-pipeline-train`: training workflow.

The deployment process uses the Prefect API URL:

```bash
export PREFECT_API_URL="http://127.0.0.1:4200/api"
```

Run the deployment script:

```bash
python deploiement_prefect.py
```

The deployment process must remain running so that scheduled executions can be served.

### 11. Listing and Running Deployments

To display the registered deployments:

```bash
prefect deployment ls
```

To execute the complete pipeline manually:

```bash
prefect deployment run 'all/ml-pipeline-all'
```

To execute the training deployment:

```bash
prefect deployment run 'train/ml-pipeline-train'
```

The execution status and task logs can then be monitored through the Prefect dashboard.

### 12. Automating the Pipeline with a Cron Schedule

To automate execution, a Cron schedule was added to the `ml-pipeline-all` deployment.

The schedule uses:

```python
Cron("*/15 * * * *", timezone="Africa/Tunis")
```

**Cron expression explanation:**

| Field | Value | Meaning |
|---|---|---|
| Minute | `*/15` | Every 15 minutes |
| Hour | `*` | Every hour |
| Day | `*` | Every day |
| Month | `*` | Every month |
| Weekday | `*` | Every day of the week |

This means the complete machine learning pipeline is automatically scheduled to run every 15 minutes.

After updating the deployment configuration, the deployment-serving process is restarted:

```bash
python deploiement_prefect.py
```

The schedule and upcoming runs can be inspected in the Prefect dashboard under:

**Deployments → ml-pipeline-all**

### 13. Final Project Structure

The main project structure is organized as follows:

```text
heart_disease/
│
├── heart.csv
├── requirements.txt
├── .flake8
│
├── main.py
├── model_pipeline.py
├── preprocess.py
├── train.py
├── evaluate.py
│
├── pipeline_prefect.py
├── deploiement_prefect.py
│
├── tests/
│   └── test_data.py
│
├── models/
│   ├── trained_models.joblib
│   └── best_heart_model.joblib
│
└── outputs/
    ├── prepared_data.joblib
    ├── model_comparison.csv
    └── test_predictions.csv
```

### 14. Conclusion

In this workshop, the Heart Disease Prediction project was transformed into an automated machine learning workflow using Prefect.

The pipeline integrates dependency installation, code formatting, quality and security checks, automated testing, data preparation, model training, evaluation, and prediction.

Prefect deployments make it possible to execute the workflow manually or automatically through a Cron schedule.

The Prefect dashboard provides a centralized interface to monitor executions, inspect task statuses, and follow the overall pipeline activity.
