"""Unit tests for the synthetic data generator."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from generate_data import make_customers, simulate_payment_behavior, PRODUCT_TIERS, REGIONS


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def customers(rng):
    return make_customers(500, rng)


@pytest.fixture
def full_dataset(customers, rng):
    return simulate_payment_behavior(customers, rng)


def test_customer_count(customers):
    assert len(customers) == 500


def test_customer_ids_unique(customers):
    assert customers["customer_id"].is_unique


def test_regions_valid(customers):
    assert set(customers["region"].unique()).issubset(set(REGIONS))


def test_product_tiers_valid(customers):
    assert set(customers["product_tier"].unique()).issubset(set(PRODUCT_TIERS.keys()))


def test_no_negative_distances(customers):
    assert (customers["distance_to_agent_km"] >= 0).all()


def test_tenure_within_bounds(customers):
    assert customers["tenure_days"].between(10, 720).all()


def test_default_label_is_binary(full_dataset):
    assert set(full_dataset["default_30d"].unique()).issubset({0, 1})


def test_default_rate_reasonable(full_dataset):
    """Default rate should be in a plausible PAYGo-industry range, not degenerate."""
    rate = full_dataset["default_30d"].mean()
    assert 0.05 < rate < 0.40


def test_payment_ratio_bounds(full_dataset):
    assert full_dataset["payment_ratio_30d"].between(0, 1.2).all()


def test_no_missing_values_in_key_columns(full_dataset):
    key_cols = [
        "customer_id", "region", "product_tier", "payment_ratio_30d",
        "default_30d", "income_index",
    ]
    assert full_dataset[key_cols].isnull().sum().sum() == 0


def test_trend_features_present(full_dataset):
    for col in ["payment_trend_ratio", "payment_volatility", "failed_txn_trend"]:
        assert col in full_dataset.columns


def test_rainy_season_flag_binary(full_dataset):
    assert set(full_dataset["rainy_season_flag"].unique()).issubset({0, 1})


def test_reproducible_with_same_seed():
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    c1 = simulate_payment_behavior(make_customers(200, rng1), rng1)
    c2 = simulate_payment_behavior(make_customers(200, rng2), rng2)
    pd.testing.assert_frame_equal(c1, c2)
