"""Unit tests for the model training pipeline."""
import sys
import json
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import train_model as tm

DATA_PATH = Path(__file__).parent.parent / "data" / "paygo_customers.csv"


@pytest.fixture(scope="module")
def loaded():
    if not DATA_PATH.exists():
        pytest.skip("data/paygo_customers.csv not generated yet — run generate_data.py first")
    return tm.load_data()


def test_leaky_columns_excluded(loaded):
    df, X, y = loaded
    for col in ["reliability_latent", "default_30d", "missed_days_30d", "missed_payment_streak"]:
        assert col not in X.columns, f"{col} should be excluded from features (label leakage)"


def test_target_is_binary(loaded):
    df, X, y = loaded
    assert set(y.unique()).issubset({0, 1})


def test_feature_lists_match_columns(loaded):
    df, X, y = loaded
    for col in tm.NUMERIC_FEATURES + tm.CATEGORICAL_FEATURES:
        assert col in X.columns, f"declared feature '{col}' missing from X"


def test_preprocessor_builds():
    pre = tm.build_preprocessor()
    assert pre is not None


def test_candidate_models_build():
    candidates = tm.build_candidates()
    assert "logistic_regression" in candidates
    assert "gradient_boosting" in candidates


def test_metrics_file_valid_after_run():
    """If train_model.py has already been run, sanity-check its output."""
    metrics_path = Path(__file__).parent.parent / "outputs" / "metrics.json"
    if not metrics_path.exists():
        pytest.skip("outputs/metrics.json not generated yet — run train_model.py first")
    with open(metrics_path) as f:
        metrics = json.load(f)
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["base_rate"] <= 1.0
    assert metrics["n_train"] > 0 and metrics["n_test"] > 0


def test_scored_customers_have_risk_tier():
    scored_path = Path(__file__).parent.parent / "outputs" / "scored_customers.csv"
    if not scored_path.exists():
        pytest.skip("outputs/scored_customers.csv not generated yet — run train_model.py first")
    scored = pd.read_csv(scored_path)
    assert "risk_score" in scored.columns
    assert "risk_tier" in scored.columns
    assert scored["risk_score"].between(0, 1).all()
    assert set(scored["risk_tier"].dropna().unique()).issubset({"Low", "Medium", "High"})
