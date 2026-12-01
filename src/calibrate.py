"""
Probability calibration for the LightGBM model.

A model can rank risk well (good ROC-AUC) yet output probabilities that don't
mean what they say — e.g. applicants it scores "30%" might actually default 45%
of the time. For a lending decision the number itself matters, so we calibrate
it and measure the improvement.

What this does:
  1. Reproduces the train/test split.
  2. Trains LightGBM, then wraps it in isotonic calibration (fit by CV on train).
  3. Measures Brier score and Expected Calibration Error (ECE) before vs after.
  4. Sets the demo's decision cutoffs from the training default rate and saves
     them to models/cutoffs.json (the test set is only used to report them).
  5. Saves a reliability diagram (reports/calibration.png) and the numbers
     (reports/calibration.json), plus the calibrated model.

Run:
  python -m src.calibrate --data data/raw --out models
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss

from src.data import build_dataset, split
from src.train import build_lgbm


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Weighted average gap between predicted confidence and observed frequency."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(y_prob, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.sum() > 0:
            conf = y_prob[mask].mean()
            acc = y_true[mask].mean()
            ece += (mask.sum() / len(y_prob)) * abs(acc - conf)
    return float(ece)


# Decision policy, in calibrated default probability, relative to the average
# default rate in the training data: approve applicants below the average,
# decline at twice the average or more, and send the rest to manual review.
APPROVE_BELOW_X_BASE = 1.0
DECLINE_AT_X_BASE = 2.0


def decision_cutoffs(y_train):
    """Cutoffs derived from training labels only, so the test set stays untouched."""
    base = float(np.mean(y_train))
    return {
        "approve_below": round(APPROVE_BELOW_X_BASE * base, 4),
        "decline_at": round(DECLINE_AT_X_BASE * base, 4),
        "train_default_rate": round(base, 4),
        "rule": f"approve < {APPROVE_BELOW_X_BASE:g}x training default rate, "
                f"decline >= {DECLINE_AT_X_BASE:g}x",
    }


def band_report(y_true, y_prob, cutoffs):
    """Share of applicants and observed default rate in each decision band."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bands = {
        "approve": y_prob < cutoffs["approve_below"],
        "review": (y_prob >= cutoffs["approve_below"]) & (y_prob < cutoffs["decline_at"]),
        "decline": y_prob >= cutoffs["decline_at"],
    }
    out = {}
    for name, mask in bands.items():
        out[name] = {
            "share": round(float(mask.mean()), 4),
            "default_rate": round(float(y_true[mask].mean()), 4) if mask.any() else None,
        }
    return out


def reliability_plot(y_true, prob_uncal, prob_cal, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="#9A9590", label="Perfectly calibrated")

    for prob, color, label in [
        (prob_uncal, "#C53030", "Uncalibrated"),
        (prob_cal, "#0A6C74", "Calibrated"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", color=color, label=label)

    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed default frequency")
    ax.set_title("Reliability diagram — LightGBM")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    reports = Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(data_dir)
    X_train, X_test, y_train, y_test = split(df)
    X_train = X_train.select_dtypes("number")
    X_test = X_test[X_train.columns]

    # uncalibrated
    base = build_lgbm().fit(X_train, y_train)
    prob_uncal = base.predict_proba(X_test)[:, 1]

    # isotonic calibration, fit by cross-validation on the training data
    calibrated = CalibratedClassifierCV(build_lgbm(), method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)
    prob_cal = calibrated.predict_proba(X_test)[:, 1]

    metrics = {
        "uncalibrated": {
            "brier": round(brier_score_loss(y_test, prob_uncal), 4),
            "ece": round(expected_calibration_error(y_test, prob_uncal), 4),
        },
        "calibrated": {
            "brier": round(brier_score_loss(y_test, prob_cal), 4),
            "ece": round(expected_calibration_error(y_test, prob_cal), 4),
        },
        "method": "isotonic (5-fold CV)",
    }

    cutoffs = decision_cutoffs(y_train)
    metrics["cutoffs"] = cutoffs
    metrics["test_bands"] = band_report(y_test, prob_cal, cutoffs)

    reliability_plot(y_test, prob_uncal, prob_cal, reports / "calibration.png")
    (reports / "calibration.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(calibrated, out_dir / "lightgbm_calibrated.joblib")
    (out_dir / "cutoffs.json").write_text(json.dumps(cutoffs, indent=2))

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved reports/calibration.png, reports/calibration.json, "
          f"{out_dir}/lightgbm_calibrated.joblib, {out_dir}/cutoffs.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="models")
    args = p.parse_args()
    main(args.data, args.out)
