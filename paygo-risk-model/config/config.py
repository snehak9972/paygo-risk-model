"""
config.py
---------
Central place for parameters shared across the pipeline, so values like
customer count or random seed aren't hardcoded in three different files.
"""

RANDOM_SEED = 42
N_CUSTOMERS = 8000

# Risk-tier cut points applied to the calibrated probability score
RISK_TIER_BINS = [-0.01, 0.2, 0.5, 1.0]
RISK_TIER_LABELS = ["Low", "Medium", "High"]

# default_30d label rule (kept here for documentation / reuse in tests)
DEFAULT_MISSED_STREAK_THRESHOLD = 7   # consecutive missed days
DEFAULT_MISSED_DAYS_THRESHOLD = 12    # missed days out of trailing 30
