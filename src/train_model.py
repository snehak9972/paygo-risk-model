"""
train_model.py
---------------
Trains and compares three default-risk models on the synthetic PAYGo
customer dataset:
  1. Logistic Regression  - interpretable baseline
  2. Gradient Boosting    - scikit-learn GBM
  3. XGBoost              - stronger boosted-tree baseline

For the best model (by cross-validated ROC-AUC) it also:
  - Calibrates probabilities (isotonic, via CalibratedClassifierCV)
  - Computes SHAP values for explainability (top drivers per prediction)
  - Writes evaluation metrics, feature importances, and per-customer
    risk scores for the dashboard

NOTE: `reliability_latent` is dropped before training - it's the ground-truth
generative variable used only to simulate the data (label leakage if used).
`missed_days_30d` and `missed_payment_streak` are also dropped - the label
is defined directly from those two columns, so including them would let the
model just re-derive the label instead of learning genuine leading-indicator
signal (payment trend, volatility, device usage, agent contacts, etc.).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

DATA_PATH = Path(__file__).parent / "../data/paygo_customers.csv"
OUT_DIR = Path(__file__).parent / "../outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEAKY_COLS = [
    "reliability_latent", "default_30d", "customer_id",
    "missed_days_30d", "missed_payment_streak",  # define the label directly
]

NUMERIC_FEATURES = [
    "income_index",
    "distance_to_agent_km",
    "tenure_days",
    "deposit_paid_usd",
    "daily_target_usd",
    "term_days",
    "avg_daily_payment_usd",
    "payment_ratio_30d",
    "payment_ratio_prior15d",
    "payment_ratio_recent15d",
    "payment_trend_ratio",
    "payment_volatility",
    "device_usage_hrs_avg",
    "agent_contacts_30d",
    "failed_txn_30d",
    "failed_txn_trend",
    "signal_strength_bars",
    "agent_tenure_months",
    "smartphone_owner",
    "is_repeat_or_referral",
    "rainy_season_flag",
]
CATEGORICAL_FEATURES = ["region", "product_tier"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    keep_cols = [c for c in df.columns if c not in LEAKY_COLS and c != "agent_id" and c != "signup_month"]
    X = df[keep_cols]
    y = df["default_30d"]
    return df, X, y


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_candidates():
    candidates = {
        "logistic_regression": Pipeline(steps=[
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "gradient_boosting": Pipeline(steps=[
            ("preprocess", build_preprocessor()),
            ("model", GradientBoostingClassifier(
                n_estimators=250, max_depth=3, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )),
        ]),
    }
    if HAS_XGB:
        candidates["xgboost"] = Pipeline(steps=[
            ("preprocess", build_preprocessor()),
            ("model", XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=42,
            )),
        ])
    return candidates


def get_feature_names(pipeline):
    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    return NUMERIC_FEATURES + cat_names


def main():
    df, X, y = load_data()

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.25, random_state=42, stratify=y
    )

    # --- 1. Compare candidate models via 5-fold CV ROC-AUC on train set ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()
    comparison = {}
    for name, pipe in candidates.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        comparison[name] = {"cv_roc_auc_mean": round(float(scores.mean()), 4),
                             "cv_roc_auc_std": round(float(scores.std()), 4)}
        print(f"{name:22s} CV ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(comparison, key=lambda k: comparison[k]["cv_roc_auc_mean"])
    print(f"\nBest model by CV: {best_name}")
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    # --- 2. Calibrate the best model's probabilities ---
    calibrated = CalibratedClassifierCV(best_pipeline, method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)

    proba_test_raw = best_pipeline.predict_proba(X_test)[:, 1]
    proba_test_cal = calibrated.predict_proba(X_test)[:, 1]
    pred_test = (proba_test_cal >= 0.5).astype(int)

    roc_auc = roc_auc_score(y_test, proba_test_cal)
    pr_auc = average_precision_score(y_test, proba_test_cal)
    brier_raw = brier_score_loss(y_test, proba_test_raw)
    brier_cal = brier_score_loss(y_test, proba_test_cal)
    cm = confusion_matrix(y_test, pred_test).tolist()
    report = classification_report(y_test, pred_test, output_dict=True)

    fpr, tpr, _ = roc_curve(y_test, proba_test_cal)
    prec, rec, _ = precision_recall_curve(y_test, proba_test_cal)

    # --- 3. Feature importances from the underlying best model ---
    feature_names = get_feature_names(best_pipeline)
    model_step = best_pipeline.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        importances = model_step.feature_importances_
    else:  # logistic regression -> use absolute coefficients
        importances = np.abs(model_step.coef_[0])
    fi = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # --- 4. SHAP explainability (tree models only) ---
    shap_summary = None
    if HAS_SHAP and best_name in ("gradient_boosting", "xgboost"):
        try:
            X_test_transformed = best_pipeline.named_steps["preprocess"].transform(X_test)
            explainer = shap.TreeExplainer(model_step)
            shap_values = explainer.shap_values(X_test_transformed)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            shap_summary = (
                pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
                .sort_values("mean_abs_shap", ascending=False)
                .reset_index(drop=True)
            )
            shap_summary.to_csv(OUT_DIR / "shap_importance.csv", index=False)
            print("\nSHAP explainability computed -> outputs/shap_importance.csv")
        except Exception as e:
            print(f"SHAP computation skipped ({e})")

    # --- 5. Score ALL customers for the dashboard / ops use-case ---
    all_proba = calibrated.predict_proba(X)[:, 1]
    scored = df.copy()
    scored["risk_score"] = all_proba.round(4)
    scored["risk_tier"] = pd.cut(
        scored["risk_score"],
        bins=[-0.01, 0.2, 0.5, 1.0],
        labels=["Low", "Medium", "High"],
    )
    scored.drop(columns=["reliability_latent"], inplace=True)
    scored.to_csv(OUT_DIR / "scored_customers.csv", index=False)

    metrics = {
        "best_model": best_name,
        "model_comparison": comparison,
        "roc_auc": round(float(roc_auc), 4),
        "pr_auc": round(float(pr_auc), 4),
        "brier_score_raw": round(float(brier_raw), 4),
        "brier_score_calibrated": round(float(brier_cal), 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "base_rate": round(float(y.mean()), 4),
        "n_features": len(feature_names),
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    fi.to_csv(OUT_DIR / "feature_importance.csv", index=False)

    curves = {
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
    }
    with open(OUT_DIR / "curves.json", "w") as f:
        json.dump(curves, f)

    print("\n=== Final model performance (calibrated, holdout test set) ===")
    print(f"Best model: {best_name}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"Brier score: raw={brier_raw:.4f} -> calibrated={brier_cal:.4f}")
    print(f"Base default rate: {y.mean():.2%}")
    print(f"\nTop 8 features ({best_name}):")
    print(fi.head(8).to_string(index=False))
    print(f"\nScored {len(scored)} customers -> {OUT_DIR / 'scored_customers.csv'}")


if __name__ == "__main__":
    main()
