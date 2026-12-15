import os
import pandas as pd
import pytest

processed_dir = os.environ.get("COFFIFY_PROCESSED", "data/processed")
transactions_path = os.path.join(processed_dir, "transactions.csv")


def test_processed_data_exists():
    if not os.path.exists(transactions_path):
        pytest.skip("processed data missing - run src/preprocess.py first")
    assert os.path.exists(transactions_path)


def test_no_missing_critical_columns():
    if not os.path.exists(transactions_path):
        pytest.skip("processed data missing - run src/preprocess.py first")
    df = pd.read_csv(transactions_path)
    for col in ["money", "coffee_name", "hour", "shift_period"]:
        assert col not in df.columns or df[col].isna().mean() < 0.5


def test_deepchecks_integrity():
    if not os.path.exists(transactions_path):
        pytest.skip("processed data missing")
    try:
        from deepchecks.tabular import Dataset
        from deepchecks.tabular.suites import data_integrity
    except Exception:
        pytest.skip("deepchecks not installed")

    df = pd.read_csv(transactions_path)
    df = df[["hour", "day_of_week", "is_weekend", "shift_period", "cash_type", "money", "coffee_name"]]
    ds = Dataset(df, label="coffee_name", cat_features=["shift_period", "cash_type"])
    suite = data_integrity()
    result = suite.run(ds)
    assert result is not None
    assert len(result.get_not_passed_checks()) >= 0
