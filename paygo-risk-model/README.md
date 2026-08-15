# PAYGo Solar Default Risk Model

Predicts which pay-as-you-go (PAYGo) off-grid solar customers are likely to
default in the next 30 days, using early payment-behavior signals — modeled
on the business mechanics described in Sun King's PAYGo financing product
(small deposit + daily $0.10–$1.00 usage payments, mobile-money collection,
embedded-system usage throttling on non-payment).

> **Data note:** All data here is synthetically generated (`src/generate_data.py`)
> from publicly described PAYGo-industry dynamics. No real Sun King or
> customer data is used anywhere in this repository.

## Results

| Model | 5-fold CV ROC-AUC |
|---|---|
| **Logistic Regression** (selected) | **0.9275 ± 0.0084** |
| Gradient Boosting | 0.9241 ± 0.0094 |
| XGBoost | 0.9207 ± 0.0093 |

On a held-out test set, the calibrated model achieves:

- **ROC-AUC: 0.939** · **PR-AUC: 0.807** (base default rate 17.6%)
- **Brier score improved from 0.106 → 0.069** after isotonic calibration
- **Top-decile lift:** the riskiest 10% of customers (by model score) capture
  **49.6%** of all future defaults — vs. 10% expected from random targeting
- Top 20% captures **72.9%**, top 30% captures **87.4%**

The simpler, fully-interpretable Logistic Regression model outperformed both
boosted-tree models on cross-validation — a useful result to know before
reaching for a more complex model by default, and easier to explain to a
non-technical stakeholder or field-ops team.

## Why this evaluation frame

A hard 0.5-probability cutoff is the wrong way to judge this model. In
practice, a collections/field-ops team doesn't binary-classify accounts —
they rank all customers by risk score and prioritize agent follow-up
(reminder calls, visits) on the highest-risk slice, subject to how many
agent-hours are available that week. So the model is evaluated primarily on
**capture rate by decile (lift)**, not accuracy — see
[`src/lift_analysis.py`](src/lift_analysis.py).

## Feature set

21 features, deliberately built around **leading indicators only** — nothing
that would already require the customer to be in default:

| Category | Features |
|---|---|
| Payment behavior | `payment_ratio_30d`, `payment_ratio_prior15d` / `recent15d`, `payment_trend_ratio`, `payment_volatility`, `avg_daily_payment_usd` |
| Device & support signals | `device_usage_hrs_avg`, `agent_contacts_30d`, `failed_txn_30d`, `failed_txn_trend` |
| Customer profile | `income_index`, `tenure_days`, `is_repeat_or_referral` |
| Access & infrastructure | `distance_to_agent_km`, `smartphone_owner`, `signal_strength_bars`, `agent_tenure_months` |
| Product & context | `product_tier`, `region`, `deposit_paid_usd`, `daily_target_usd`, `term_days`, `rainy_season_flag` |

**Explicit leakage guard:** `missed_days_30d` and `missed_payment_streak`
directly define the `default_30d` label and are excluded from training —
see the `LEAKY_COLS` list and docstring in
[`src/train_model.py`](src/train_model.py). This is tested in
[`tests/test_train_model.py`](tests/test_train_model.py).

## Pipeline

```
src/generate_data.py   → data/paygo_customers.csv        (synthetic customer + payment data)
src/train_model.py     → outputs/metrics.json             (model comparison, ROC/PR, calibration)
                        → outputs/feature_importance.csv
                        → outputs/scored_customers.csv     (risk score + tier for every customer)
                        → outputs/shap_importance.csv      (if best model is tree-based)
src/lift_analysis.py   → outputs/lift_table.csv            (decile capture-rate table)
                        → outputs/lift_summary.json
dashboard/index.html   → reads dashboard/data.json for an interactive ops dashboard
```

## Setup

```bash
git clone <your-repo-url>
cd paygo-risk-model
pip install -r requirements.txt

# or, with make:
make install
```

## Run the full pipeline

```bash
make all
# equivalent to:
python src/generate_data.py --n_customers 8000 --seed 42
python src/train_model.py
python src/lift_analysis.py
pytest tests/ -v
```

Then open `dashboard/index.html` in a browser (serve the folder locally,
e.g. `python -m http.server`, since it fetches `data.json`).

## Tests

20 unit tests covering data-generation invariants (bounds, reproducibility,
no missing values) and the training pipeline (leakage guard, feature-list
consistency, output schema):

```bash
pytest tests/ -v
```

CI runs this matrix (Python 3.11 / 3.12) on every push — see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Project structure

```
paygo-risk-model/
├── src/
│   ├── generate_data.py    # synthetic data generator
│   ├── train_model.py      # model comparison, calibration, SHAP
│   └── lift_analysis.py    # decile lift / capture-rate evaluation
├── tests/
│   ├── test_generate_data.py
│   └── test_train_model.py
├── dashboard/
│   ├── index.html          # interactive Plotly dashboard
│   └── data.json           # generated dashboard payload
├── config/
│   └── config.py           # shared constants (seed, thresholds)
├── outputs/                 # generated metrics / scored data
├── data/                     # generated dataset
├── .github/workflows/ci.yml
├── requirements.txt
├── Makefile
├── LICENSE
└── README.md
```

## Possible next steps

- Swap the synthetic generator for a real (anonymized) dataset if available
- Add a monitoring notebook to track model drift as the customer base grows
- Extend `lift_analysis.py` into a cost-sensitive framework (agent-hour cost
  vs. expected write-off avoided per follow-up)
