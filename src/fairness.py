"""Fairness audit: compare outcomes across gender groups and mitigate bias.

Run:  python -m src.fairness --model models/lightgbm.joblib --data data/raw --out reports/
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
from sklearn.metrics import confusion_matrix

from src.data import build_dataset, split


PROTECTED = "CODE_GENDER"   # Home Credit encodes M / F
THRESHOLD = 0.5


def _rates(y_true, y_pred):
    """Approval rate, TPR, FPR, FNR from binary predictions."""
    if len(y_true) == 0:
        return {}
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "approval_rate": round(float((y_pred == 0).mean()), 4),
        "tpr": round(float(tp / max(tp + fn, 1)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "fnr": round(float(fn / max(fn + tp, 1)), 4),
    }


def audit_groups(model, X, y, groups):
    """Per-group metrics at the default threshold."""
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= THRESHOLD).astype(int)

    result = {}
    for g in groups.unique():
        mask = groups == g
        result[g] = _rates(y[mask], preds[mask])
    return result


def compute_gaps(per_group: dict):
    """Return absolute gap for each metric between the two gender groups."""
    keys = sorted(per_group.keys())
    if len(keys) < 2:
        return {}
    a, b = per_group[keys[0]], per_group[keys[1]]
    return {
        "groups": keys,
        "approval_rate_gap": round(abs(a["approval_rate"] - b["approval_rate"]), 4),
        "tpr_gap": round(abs(a["tpr"] - b["tpr"]), 4),
        "fpr_gap": round(abs(a["fpr"] - b["fpr"]), 4),
        "fnr_gap": round(abs(a["fnr"] - b["fnr"]), 4),
    }


def find_equal_opportunity_threshold(model, X, y, groups, grid_n=200):
    """Adjust per-group thresholds to equalize FNR (equal opportunity).

    Returns dict with each group's custom threshold, plus the resulting FNR gap.
    """
    proba = model.predict_proba(X)[:, 1]
    unique = sorted(groups.unique())
    thresholds = {}
    target_fnr = None

    # Step 1: compute the overall target FNR at the default threshold
    preds = (proba >= THRESHOLD).astype(int)
    tp = ((preds == 1) & (y == 1)).sum()
    fn = ((preds == 0) & (y == 1)).sum()
    target_fnr = fn / max(fn + tp, 1)

    # Step 2: for each group find the threshold that gives that FNR
    for g in unique:
        mask = groups == g
        g_proba = proba[mask]
        g_y = y[mask]
        best_t = THRESHOLD
        best_diff = abs(_fnr_at(g_y, g_proba, THRESHOLD) - target_fnr)
        for t in np.linspace(0.01, 0.99, grid_n):
            diff = abs(_fnr_at(g_y, g_proba, t) - target_fnr)
            if diff < best_diff:
                best_diff = diff
                best_t = t
        thresholds[g] = round(float(best_t), 4)

    # Step 3: compute post-mitigation FNR gap
    post_fnrs = {}
    for g in unique:
        mask = groups == g
        post_fnrs[g] = _fnr_at(y[mask], proba[mask], thresholds[g])

    vals = list(post_fnrs.values())
    return {
        "thresholds": thresholds,
        "post_fnrs": {k: round(v, 4) for k, v in post_fnrs.items()},
        "fnr_gap_after": round(abs(vals[0] - vals[1]), 4) if len(vals) == 2 else None,
    }


def _fnr_at(y, proba, t):
    preds = (proba >= t).astype(int)
    tp = ((preds == 1) & (y == 1)).sum()
    fn = ((preds == 0) & (y == 1)).sum()
    return fn / max(fn + tp, 1)


def plot_fairness(per_group: dict, out_dir: Path):
    """Bar chart comparing approval rate, TPR, FPR, FNR by group."""
    groups = sorted(per_group.keys())
    metrics = ["approval_rate", "tpr", "fpr", "fnr"]
    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    for i, g in enumerate(groups):
        vals = [per_group[g].get(m, 0) for m in metrics]
        ax.bar(x + i * width, vals, width, label=g)

    ax.set_ylabel("Rate")
    ax.set_title("Fairness Metrics by Gender")
    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(["Approval Rate", "TPR", "FPR", "FNR"])
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(out_dir / "fairness_chart.png", dpi=120)
    plt.close(fig)
    print(f"Saved {out_dir / 'fairness_chart.png'}")


def main(model_path: str, data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    df = build_dataset(data_dir)
    _, X_test, _, y_test = split(df)
    X_test = X_test.copy()

    # Keep the protected attribute aside, not in the model features
    groups = df.loc[X_test.index, PROTECTED].copy()
    X_test = X_test.select_dtypes("number")

    per_group = audit_groups(model, X_test, y_test, groups)
    gaps = compute_gaps(per_group)
    mitigation = find_equal_opportunity_threshold(model, X_test, y_test, groups)

    result = {
        "per_group": per_group,
        "gaps": gaps,
        "mitigation_equal_opportunity": mitigation,
    }

    (out_dir / "fairness.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    plot_fairness(per_group, out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    main(args.model, args.data, args.out)
