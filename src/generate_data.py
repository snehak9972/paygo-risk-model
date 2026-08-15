"""
generate_data.py
-----------------
Generates a synthetic dataset that mimics Sun King's Pay-As-You-Go (PAYGo)
solar customer base. Real Sun King data is not public, so this simulator
encodes realistic PAYGo dynamics described in their JD and public materials:

  - Small upfront deposit, then daily usage payments of $0.10 - $1.00
  - Payments collected via mobile money + 20,000 field agents
  - Device usage regulated by an embedded system based on payment status
  - Customers own the device after 1-2 years (~365-730 days) of payments

v2 adds a richer, more realistic feature set on top of the v1 baseline:
  - Payment TREND (last-15d vs prior-15d ratio) - a leading indicator that
    catches customers who are *starting* to slip, not just already slipped
  - Payment volatility (std dev of daily payment ratio) - erratic payers
    are riskier than consistently-low-but-steady payers
  - Mobile money transaction failure TREND - rising failures often precede
    default even when the customer isn't at fault (network/agent issues)
  - Smartphone ownership + network signal strength - affects ability to
    pay via mobile money vs needing an in-person agent visit
  - Rainy-season flag - off-grid solar customers in agriculture-dependent
    households often have seasonal cash flow tied to harvest cycles
  - Prior product upgrade / referral status - loyalty / trust signals
  - Agent tenure (how long the assigned field agent has worked there) -
    proxy for service quality / relationship continuity

Usage:
    python3 generate_data.py --n_customers 8000 --seed 42
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

REGIONS = ["Uttar Pradesh", "Bihar", "Jharkhand", "West Bengal", "Assam", "Odisha"]
PRODUCT_TIERS = {
    "Sun King Home 40": {"deposit": 8.0, "daily_target": 0.15, "term_days": 365},
    "Sun King Home 120": {"deposit": 15.0, "daily_target": 0.35, "term_days": 545},
    "Sun King Home 400": {"deposit": 30.0, "daily_target": 0.65, "term_days": 730},
}
AGENT_COUNT = 250  # field agents in this synthetic region cluster

PAYGO_DEPOSIT = {k: v["deposit"] for k, v in PRODUCT_TIERS.items()}
PAYGO_TARGET = {k: v["daily_target"] for k, v in PRODUCT_TIERS.items()}
PAYGO_TERM = {k: v["term_days"] for k, v in PRODUCT_TIERS.items()}

# Rough rainy-season months by region (monsoon-affected agri income cycles)
RAINY_MONTHS = {
    "Uttar Pradesh": {6, 7, 8, 9}, "Bihar": {6, 7, 8, 9},
    "Jharkhand": {6, 7, 8, 9}, "West Bengal": {6, 7, 8, 9, 10},
    "Assam": {5, 6, 7, 8, 9}, "Odisha": {6, 7, 8, 9},
}


def make_customers(n_customers: int, rng: np.random.Generator) -> pd.DataFrame:
    tiers = rng.choice(list(PRODUCT_TIERS.keys()), size=n_customers, p=[0.5, 0.35, 0.15])
    regions = rng.choice(REGIONS, size=n_customers)
    agent_ids = rng.integers(1, AGENT_COUNT + 1, size=n_customers)

    # Household income proxy (unobserved in real life, drives behavior here)
    income_index = rng.normal(50, 15, size=n_customers).clip(10, 100)

    # Distance from agent hub in km -> affects ability to pay in person / get support
    distance_km = rng.exponential(scale=6, size=n_customers).clip(0.5, 40)

    # Days since activation (customer tenure), 10 to 720 days
    tenure_days = rng.integers(10, 721, size=n_customers)

    # --- New features ---
    # Smartphone ownership drives mobile-money reliability
    smartphone_owner = rng.binomial(1, 0.55 + 0.3 * (income_index / 100), size=n_customers)

    # Network signal strength (0-5 bars), weaker in remote/high-distance areas
    signal_strength = (5 - (distance_km / 40) * 3 + rng.normal(0, 0.6, n_customers)).clip(0, 5).round(1)

    # Agent tenure in months - longer-tenured agents build trust/reliability with customers
    agent_tenure_months = rng.exponential(scale=14, size=n_customers).clip(1, 60).round(1)

    # Prior product upgrade (repeat customer) or referral signup - loyalty signal
    is_repeat_or_referral = rng.binomial(1, 0.18, size=n_customers)

    # Current calendar month at scoring time (for seasonality feature)
    signup_month = rng.integers(1, 13, size=n_customers)

    df = pd.DataFrame({
        "customer_id": [f"SK{100000+i}" for i in range(n_customers)],
        "region": regions,
        "product_tier": tiers,
        "agent_id": [f"AGT{a:04d}" for a in agent_ids],
        "income_index": income_index.round(1),
        "distance_to_agent_km": distance_km.round(2),
        "tenure_days": tenure_days,
        "smartphone_owner": smartphone_owner,
        "signal_strength_bars": signal_strength,
        "agent_tenure_months": agent_tenure_months,
        "is_repeat_or_referral": is_repeat_or_referral,
        "signup_month": signup_month,
    })
    df["rainy_season_flag"] = df.apply(
        lambda r: int(r["signup_month"] in RAINY_MONTHS[r["region"]]), axis=1
    )
    df["deposit_paid_usd"] = df["product_tier"].map(PAYGO_DEPOSIT)
    df["daily_target_usd"] = df["product_tier"].map(PAYGO_TARGET)
    df["term_days"] = df["product_tier"].map(PAYGO_TERM)
    return df


def simulate_payment_behavior(customers: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    For each customer, simulate a latent 'reliability' score driven by
    income, distance to agent, tenure, smartphone/network access, agent
    quality, loyalty status, and seasonality — then derive trailing-30-day
    AND split 15d/15d payment behavior so the model can see trend, not
    just a snapshot.
    """
    n = len(customers)

    reliability = (
        0.40
        + 0.24 * (customers["income_index"] / 100)
        - 0.12 * (customers["distance_to_agent_km"] / 40)
        + 0.08 * np.tanh(customers["tenure_days"] / 200)
        + 0.06 * customers["smartphone_owner"]
        + 0.05 * (customers["signal_strength_bars"] / 5)
        + 0.04 * np.tanh(customers["agent_tenure_months"] / 24)
        + 0.07 * customers["is_repeat_or_referral"]
        - 0.06 * customers["rainy_season_flag"]
        + rng.normal(0, 0.08, size=n)
    ).clip(0.05, 0.98)

    # Split trailing window into two 15-day halves to compute TREND
    def sample_missed_days(rel, days, rng_local):
        rate = (1 - rel) * rng_local.beta(2, 5, size=len(rel)) * 2.2
        rate = rate.clip(0, 1)
        return (rate * days).round().astype(int).clip(0, days)

    missed_days_prior15 = sample_missed_days(reliability, 15, rng)
    # Recent half has slightly independent noise -> creates genuine trend signal
    reliability_recent = (reliability + rng.normal(0, 0.05, size=n)).clip(0.05, 0.98)
    missed_days_recent15 = sample_missed_days(reliability_recent, 15, rng)

    missed_days_30d = missed_days_prior15 + missed_days_recent15

    # Consecutive missed-payment streak (device lockout risk indicator)
    safe_missed = np.clip(missed_days_30d, 1, None)
    streak = np.where(
        missed_days_30d > 0,
        rng.integers(1, safe_missed + 1),
        0,
    )

    # Payment ratio per half -> trend + volatility features
    payment_ratio_prior15 = ((15 - missed_days_prior15) / 15 * rng.normal(1.0, 0.06, n)).clip(0.05, 1.15)
    payment_ratio_recent15 = ((15 - missed_days_recent15) / 15 * rng.normal(1.0, 0.06, n)).clip(0.05, 1.15)
    payment_ratio_30d = ((payment_ratio_prior15 + payment_ratio_recent15) / 2).round(3)
    payment_trend_ratio = (payment_ratio_recent15 / payment_ratio_prior15.clip(lower=0.05)).round(3)
    payment_volatility = (np.abs(payment_ratio_recent15 - payment_ratio_prior15)).round(3)

    avg_daily_payment_usd = (customers["daily_target_usd"] * payment_ratio_30d).round(3)

    # Device usage hours/day - embedded system throttles usage when underpaid
    device_usage_hrs = (payment_ratio_30d * rng.normal(6.5, 1.0, size=n)).clip(0.5, 10).round(2)

    # Number of agent visits / support contacts in last 30 days
    agent_contacts_30d = rng.poisson(lam=(1.5 - reliability), size=n).clip(0, 8)

    # Mobile money txn failures - split into two halves for TREND
    failed_txn_prior15 = rng.poisson(lam=(1 - reliability) * 1.5, size=n).clip(0, 10)
    failed_txn_recent15 = rng.poisson(lam=(1 - reliability_recent) * 1.5, size=n).clip(0, 10)
    failed_txn_30d = failed_txn_prior15 + failed_txn_recent15
    failed_txn_trend = (failed_txn_recent15 - failed_txn_prior15)

    out = customers.copy()
    out["reliability_latent"] = reliability.round(3)  # kept for validation only, dropped before modeling
    out["missed_days_30d"] = missed_days_30d
    out["missed_payment_streak"] = streak
    out["avg_daily_payment_usd"] = avg_daily_payment_usd
    out["payment_ratio_30d"] = payment_ratio_30d
    out["payment_ratio_prior15d"] = payment_ratio_prior15.round(3)
    out["payment_ratio_recent15d"] = payment_ratio_recent15.round(3)
    out["payment_trend_ratio"] = payment_trend_ratio.replace([np.inf, -np.inf], 2.0).clip(0, 3)
    out["payment_volatility"] = payment_volatility
    out["device_usage_hrs_avg"] = device_usage_hrs
    out["agent_contacts_30d"] = agent_contacts_30d
    out["failed_txn_30d"] = failed_txn_30d
    out["failed_txn_trend"] = failed_txn_trend

    # DEFAULT_30D label: customer is "at risk" if streak >= 7 consecutive
    # missed days OR missed >= 40% of the last 30 days.
    out["default_30d"] = (
        (out["missed_payment_streak"] >= 7) | (out["missed_days_30d"] >= 12)
    ).astype(int)

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_customers", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="../data/paygo_customers.csv")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    customers = make_customers(args.n_customers, rng)
    full = simulate_payment_behavior(customers, rng)

    out_path = Path(__file__).parent / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)

    print(f"Generated {len(full)} customers -> {out_path}")
    print(f"Default rate: {full['default_30d'].mean():.2%}")
    print(full["region"].value_counts())


if __name__ == "__main__":
    main()
