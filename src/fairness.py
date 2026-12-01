"""Fairness audit: compare outcomes across gender groups and mitigate bias.

Protocol (so the reported result is not tuned on the data it is scored on):

  1. Reproduce the usual train/test split. The model never saw the test rows.
  2. Split the test rows 50/50, stratified by default label and gender, into
       - a *tuning* half, used only to choose the per-group thresholds, and
       - a *report* half, used only to measure the result.
  3. Report per-group metrics, gaps, and the effect of mitigation on the report
     half, with bootstrap 95% confidence intervals for the (signed) FNR gap.

The thresholds are also scored on the tuning half ("in-sample") so the
difference between the optimistic and the honest number is visible.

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
from sklearn.model_selection import train_test_split

from src.data import build_dataset, split


PROTECTED = "CODE_GENDER"   # Home Credit encodes M / F (plus a handful of "XNA")
GROUPS = ["F", "M"]
THRESHOLD = 0.5
SEED = 42
N_BOOT = 1000


def _rates(y_true, y_pred):
    """Approval rate, TPR, FPR, FNR from binary predictions (1 = predicted default)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return {}
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "n_defaults": int(tp + fn),
        "approval_rate": round(float((y_pred == 0).mean()), 4),
        "tpr": round(float(tp / max(tp + fn, 1)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "fnr": round(float(fn / max(fn + tp, 1)), 4),
    }


def _fnr_at(y, proba, t):
    y, proba = np.asarray(y), np.asarray(proba)
    preds = proba >= t
    pos = y == 1
    return float((~preds & pos).sum() / max(pos.sum(), 1))


def _predict(proba, groups, thresholds):
    """Binary predictions using one threshold per group (a float applies to everyone)."""
    if not isinstance(thresholds, dict):
        return (proba >= thresholds).astype(int)
    t = groups.map(thresholds).to_numpy(dtype=float)
    return (proba >= t).astype(int)


def per_group_metrics(y, preds, groups):
    return {g: _rates(y[groups == g], preds[(groups == g).to_numpy()]) for g in GROUPS}


def compute_gaps(per_group: dict):
    """Absolute gap for each metric between the two gender groups."""
    a, b = per_group[GROUPS[0]], per_group[GROUPS[1]]
    return {
        f"{m}_gap": round(abs(a[m] - b[m]), 4)
        for m in ["approval_rate", "tpr", "fpr", "fnr"]
    }


def bootstrap_fnr_gap(y, preds, groups, n_boot=N_BOOT, seed=SEED):
    """95% CI for the signed gap FNR_F - FNR_M, resampling rows within each group.

    An interval that contains 0 means the gap is not distinguishable from noise.
    """
    rng = np.random.default_rng(seed)
    y, g = np.asarray(y), np.asarray(groups)
    fnrs = []
    for name in GROUPS:
        mask = g == name
        yg, pg = y[mask], preds[mask]
        idx = rng.integers(0, len(yg), size=(n_boot, len(yg)))
        yb, pb = yg[idx], pg[idx]
        pos = yb == 1
        fnrs.append(((pb == 0) & pos).sum(axis=1) / np.maximum(pos.sum(axis=1), 1))
    gaps = fnrs[0] - fnrs[1]
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def fit_equal_opportunity_thresholds(y, proba, groups, grid_n=981):
    """Per-group thresholds that bring each group's FNR to the overall FNR at 0.5.

    Fit on the tuning half only.
    """
    target_fnr = _fnr_at(y, proba, THRESHOLD)
    grid = np.linspace(0.01, 0.99, grid_n)
    thresholds = {}
    for g in GROUPS:
        mask = (groups == g).to_numpy()
        diffs = [abs(_fnr_at(y[mask], proba[mask], t) - target_fnr) for t in grid]
        thresholds[g] = round(float(grid[int(np.argmin(diffs))]), 4)
    return thresholds, round(target_fnr, 4)


def evaluate(y, proba, groups, thresholds):
    preds = _predict(proba, groups, thresholds)
    per_group = per_group_metrics(y, preds, groups)
    return {
        "thresholds": thresholds,
        "overall": _rates(y, preds),
        "per_group": per_group,
        "gaps": compute_gaps(per_group),
        "fnr_gap_f_minus_m": round(per_group["F"]["fnr"] - per_group["M"]["fnr"], 4),
        "fnr_gap_f_minus_m_95ci": bootstrap_fnr_gap(y, preds, groups),
    }


def split_holdout(X, y, groups, seed=SEED):
    """Split the test rows 50/50 into tuning and report halves."""
    strata = y.astype(str) + "_" + groups.astype(str)
    return train_test_split(X, y, groups, test_size=0.5, stratify=strata, random_state=seed)


def run_audit(proba_fn, X_test, y_test, groups):
    """Full protocol on already-split test data. `proba_fn(X)` returns P(default)."""
    keep = groups.isin(GROUPS)
    excluded = int((~keep).sum())
    X_test, y_test, groups = X_test[keep], y_test[keep], groups[keep]

    X_tune, X_rep, y_tune, y_rep, g_tune, g_rep = split_holdout(X_test, y_test, groups)
    p_tune, p_rep = proba_fn(X_tune), proba_fn(X_rep)

    thresholds, target_fnr = fit_equal_opportunity_thresholds(y_tune.to_numpy(), p_tune, g_tune)

    before = evaluate(y_rep, p_rep, g_rep, THRESHOLD)
    after = evaluate(y_rep, p_rep, g_rep, thresholds)
    in_sample_after = evaluate(y_tune, p_tune, g_tune, thresholds)

    return {
        "protocol": (
            "Test split halved (stratified by label and gender). Thresholds fit on the "
            "tuning half; all headline numbers are from the report half."
        ),
        "n_tune": int(len(y_tune)),
        "n_report": int(len(y_rep)),
        "excluded_other_gender": excluded,
        "default_threshold": THRESHOLD,
        "target_fnr_from_tuning": target_fnr,
        "report": {"before_mitigation": before, "after_mitigation": after},
        "tuning_half_in_sample": {
            "fnr_gap_after": in_sample_after["gaps"]["fnr_gap"],
            "note": "Optimistic: scored on the same rows the thresholds were fit on.",
        },
    }


def plot_fairness(before: dict, after: dict, out_dir: Path):
    """Per-group rates on the report half, before vs after mitigation."""
    metrics = ["approval_rate", "tpr", "fpr", "fnr"]
    labels = ["Approval rate", "TPR", "FPR", "FNR"]
    x = np.arange(len(metrics))
    width = 0.2
    colors = {"F": "#0A6C74", "M": "#C53030"}

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (stage, res, alpha) in enumerate([("before", before, 0.45), ("after", after, 1.0)]):
        for j, g in enumerate(GROUPS):
            vals = [res["per_group"][g][m] for m in metrics]
            ax.bar(x + (i * 2 + j - 1.5) * width, vals, width,
                   color=colors[g], alpha=alpha, label=f"{g} ({stage})")

    ax.set_ylabel("Rate")
    ax.set_title("Fairness by gender, report half: default threshold vs equal-opportunity thresholds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(ncol=2, fontsize=8)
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

    # The protected attribute is kept aside; it is not a model feature.
    groups = df.loc[X_test.index, PROTECTED].copy()
    X_test = X_test.select_dtypes("number")
    if hasattr(model, "feature_names_in_"):
        X_test = X_test[list(model.feature_names_in_)]

    result = run_audit(lambda X: model.predict_proba(X)[:, 1], X_test, y_test, groups)
    result["model"] = str(model_path)

    (out_dir / "fairness.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

    plot_fairness(result["report"]["before_mitigation"],
                  result["report"]["after_mitigation"], out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    main(args.model, args.data, args.out)
