"""Per-applicant explanations using SHAP and simple counterfactuals.

Run:  python -m src.explain --model models/lightgbm.joblib --data data/raw --out reports/
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data import ID_COL, TARGET, build_dataset, split


# Features an applicant can realistically change (not age, gender, etc.)
ACTIONABLE_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_EMPLOYED",
    "DAYS_LAST_PHONE_CHANGE",
]


def get_shap_values(model, X):
    """Compute SHAP values for a LightGBM model."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    # LightGBM binary returns [class0, class1] — take class1
    if isinstance(sv, list):
        sv = sv[1]
    return sv, explainer.expected_value


def top_reasons(shap_values, X, idx=0, k=5):
    """Return the k features with the largest SHAP impact for one applicant."""
    row_shap = pd.Series(shap_values[idx], index=X.columns)
    order = row_shap.abs().sort_values(ascending=False).index[:k]
    reasons = []
    for feat in order:
        impact = row_shap[feat]
        direction = "increases" if impact > 0 else "decreases"
        reasons.append({
            "feature": feat,
            "value": round(float(X.iloc[idx][feat]), 4) if not pd.isna(X.iloc[idx][feat]) else None,
            "shap_impact": round(float(impact), 4),
            "direction": f"{direction} risk",
        })
    return reasons


def find_counterfactual(model, X, idx, threshold=0.5):
    """For a high-risk applicant, find the smallest change to one actionable
    feature that would bring the predicted probability below the threshold.

    Only searches features an applicant can realistically change.
    Returns None if no single-feature change is enough.
    """
    row = X.iloc[[idx]].copy()
    base_prob = model.predict_proba(row)[0, 1]

    if base_prob < threshold:
        return {"message": "Applicant is already below the risk threshold."}

    best = None
    for feat in ACTIONABLE_FEATURES:
        if feat not in row.columns:
            continue
        original = row[feat].iloc[0]
        if pd.isna(original):
            continue

        # Try improvements in 5% steps up to 50% change
        for pct in range(5, 55, 5):
            trial = row.copy()
            # For income: increase; for credit/annuity: decrease; for days: context-dependent
            if feat in ("AMT_INCOME_TOTAL",):
                trial[feat] = original * (1 + pct / 100)
            else:
                trial[feat] = original * (1 - pct / 100)

            new_prob = model.predict_proba(trial)[0, 1]
            if new_prob < threshold:
                change = {
                    "feature": feat,
                    "original_value": round(float(original), 2),
                    "new_value": round(float(trial[feat].iloc[0]), 2),
                    "change_pct": pct if feat == "AMT_INCOME_TOTAL" else -pct,
                    "original_risk": round(float(base_prob), 4),
                    "new_risk": round(float(new_prob), 4),
                }
                if best is None or abs(change["change_pct"]) < abs(best["change_pct"]):
                    best = change
                break

    return best


def save_shap_summary_plot(shap_values, X, out_dir):
    """Save the global SHAP summary plot."""
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150)
    plt.close()
    print(f"Saved SHAP summary plot to {out_dir / 'shap_summary.png'}")


def main(model_path, data_dir, out_dir):
    model_path = Path(model_path)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    df = build_dataset(data_dir)
    _, X_test, _, y_test = split(df)
    X_test = X_test.select_dtypes("number")

    # If model is a pipeline, get the final estimator's feature names
    if hasattr(model, "feature_names_in_"):
        X_test = X_test[model.feature_names_in_]

    print(f"Computing SHAP values for {len(X_test)} test samples...")
    sv, base_value = get_shap_values(model, X_test)

    # Global summary plot
    save_shap_summary_plot(sv, X_test, out_dir)

    # Pick example applicants: one high-risk, one low-risk, one thin-file
    probs = model.predict_proba(X_test)[:, 1]
    high_risk_idx = int(np.argmax(probs))
    low_risk_idx = int(np.argmin(probs))
    thin_mask = X_test["is_thin_file"] == 1
    thin_indices = X_test.index[thin_mask]
    thin_risk_idx = X_test.index.get_loc(thin_indices[np.argmax(probs[thin_mask])])

    examples = {}
    for label, idx in [("high_risk", high_risk_idx), ("low_risk", low_risk_idx), ("thin_file_high_risk", thin_risk_idx)]:
        reasons = top_reasons(sv, X_test, idx)
        cf = find_counterfactual(model, X_test, idx)
        examples[label] = {
            "predicted_risk": round(float(probs[idx]), 4),
            "actual_default": int(y_test.iloc[idx]),
            "top_reasons": reasons,
            "counterfactual": cf,
        }

    report = {
        "base_value": round(float(base_value) if not isinstance(base_value, list) else float(base_value[1]), 4),
        "n_test_samples": len(X_test),
        "example_explanations": examples,
    }

    (out_dir / "explanations.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/lightgbm.joblib")
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    main(args.model, args.data, args.out)
