import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

PROJECT_DIR = Path(__file__).resolve().parent


def run_command(command):
    """Run a terminal command from the project directory."""
    subprocess.run(command, cwd=PROJECT_DIR, check=True)


@task(name="Install dependencies")
def install_dependencies():
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    run_command([
        sys.executable, "-m", "pip", "install",
        "black", "flake8", "bandit", "pytest"
    ])


@task(name="Code formatting")
def check_formatting():
    run_command([
        sys.executable, "-m", "black", "--check",
        "main.py", "model_pipeline.py", "preprocess.py",
        "train.py", "evaluate.py"
    ])


@task(name="Code quality")
def check_code_quality():
    run_command([
        sys.executable, "-m", "flake8",
        "--exclude=venv,.venv,__pycache__",
        "main.py", "model_pipeline.py", "preprocess.py",
        "train.py", "evaluate.py"
    ])


@task(name="Code security")
def check_security():
    run_command([
        sys.executable, "-m", "bandit", "-r",
        "main.py", "model_pipeline.py", "preprocess.py",
        "train.py", "evaluate.py"
    ])


@task(name="Run unit tests")
def run_tests():
    run_command([sys.executable, "-m", "pytest", "-v"])


@task(name="Data preparation")
def prepare_data():
    run_command([sys.executable, "main.py", "--prepare_data"])


@task(name="Model training")
def train_model():
    run_command([sys.executable, "main.py", "--train_model"])


@task(name="Model evaluation")
def evaluate_model():
    run_command([sys.executable, "main.py", "--test_model"])
    run_command([sys.executable, "main.py", "--evaluate_model"])


@task(name="Prediction")
def make_prediction():
    run_command([sys.executable, "main.py", "--predict"])


@task(name="Clean temporary files")
def clean_files():
    for folder_name in ["__pycache__", ".pytest_cache"]:
        for folder in PROJECT_DIR.rglob(folder_name):
            if "venv" not in folder.parts and ".venv" not in folder.parts:
                shutil.rmtree(folder, ignore_errors=True)
    print("Temporary files cleaned.")


@task(name="Launch API")
def launch_api():
    print("API launch will be configured in the next step.")


@flow(name="Install flow")
def install_flow():
    install_dependencies()


@flow(name="Prepare flow")
def prepare_flow():
    prepare_data()


@flow(name="train")
def train_flow():
    train_model()


@flow(name="Evaluate flow")
def evaluate_flow():
    evaluate_model()


@flow(name="Predict flow")
def predict_flow():
    make_prediction()


@flow(name="Test flow")
def test_flow():
    run_tests()


@flow(name="Clean flow")
def clean_flow():
    clean_files()


@flow(name="API flow")
def api_flow():
    launch_api()


@flow(name="all")
def all_flow():
    install_dependencies()
    check_formatting()
    check_code_quality()
    check_security()
    run_tests()
    prepare_data()
    train_model()
    evaluate_model()
    make_prediction()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the Heart Disease Prefect pipeline"
    )
    parser.add_argument(
        "--flow",
        choices=[
            "all", "install", "prepare", "train",
            "evaluate", "predict", "test", "clean", "api"
        ],
        default="all"
    )
    selected_flow = parser.parse_args().flow

    flows = {
        "all": all_flow,
        "install": install_flow,
        "prepare": prepare_flow,
        "train": train_flow,
        "evaluate": evaluate_flow,
        "predict": predict_flow,
        "test": test_flow,
        "clean": clean_flow,
        "api": api_flow,
    }

    flows[selected_flow]()
