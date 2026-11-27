from pathlib import Path
import pandas as pd


def test_dataset_exists():
    data_path = Path(__file__).resolve().parent.parent / "heart.csv"
    assert data_path.exists(), "heart.csv was not found"


def test_dataset_is_not_empty():
    data_path = Path(__file__).resolve().parent.parent / "heart.csv"
    data = pd.read_csv(data_path)

    assert not data.empty, "The dataset is empty"
    assert len(data.columns) > 0, "The dataset has no columns"
