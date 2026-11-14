"""
Data-drift monitoring with Population Stability Index (PSI).

A model trained on one population silently degrades when the applicants it scores
start to look different (an economic shift, a new market, a data-pipeline change).
PSI measures how far a feature's distribution has moved from the training baseline.

Rule of thumb:  PSI < 0.1  no real change
                0.1-0.2    moderate shift, worth watching
                > 0.2      significant drift, investigate / retrain

This script computes PSI for every feature on (a) the natural test set — which
should be stable — and (b) a deliberately shifted batch, to show the monitor
actually catches drift. It writes reports/drift.json and reports/drift.png.

Run:
  python -m src.drift --data data/raw --out reports
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import build_dataset, split


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between a reference (expected) and a new (actual) sample, using
    quantile bin edges from the reference."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    exp_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    act_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    # avoid div-by-zero / log(0)
    exp_pct = np.clip(exp_pct, 1e-4, None)
    act_pct = np.clip(act_pct, 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, features) -> dict:
    out = {}
    for f in features:
        out[f] = round(compute_psi(reference[f].values, current[f].values), 4)
    return out


def _band(psi: float) -> str:
    if psi > 0.2:
        return "significant"
    if psi > 0.1:
        return "moderate"
    return "stable"


def simulate_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Create a drifted batch: younger, lower-income applicants with weaker scores —
    the kind of population shift a lender would want flagged."""
    shifted = df.copy()
    if "AMT_INCOME_TOTAL" in shifted:
        shifted["AMT_INCOME_TOTAL"] *= 0.7
    if "DAYS_BIRTH" in shifted:
        shifted["DAYS_BIRTH"] *= 0.6  # younger
    if "EXT_SOURCE_2" in shifted:
        shifted["EXT_SOURCE_2"] = (shifted["EXT_SOURCE_2"] * 0.6).clip(0, 1)
    if "EXT_SOURCE_3" in shifted:
        shifted["EXT_SOURCE_3"] = (shifted["EXT_SOURCE_3"] * 0.6).clip(0, 1)
    return shifted


def drift_plot(natural: dict, shifted: dict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # top features by shifted PSI
    top = sorted(shifted, key=shifted.get, reverse=True)[:10][::-1]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(y - 0.2, [natural[f] for f in top], height=0.4, color="#0A6C74", label="Natural test batch")
    ax.barh(y + 0.2, [shifted[f] for f in top], height=0.4, color="#C53030", label="Shifted batch")
    ax.axvline(0.2, color="#D4A017", ls="--", lw=1, label="Significant-drift threshold (0.2)")
    ax.set_yticks(y); ax.set_yticklabels([f.replace("_", " ") for f in top], fontsize=8)
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Feature drift — natural vs shifted batch")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(data_dir)
    X_train, X_test, _, _ = split(df)
    X_train = X_train.select_dtypes("number")
    X_test = X_test[X_train.columns]
    features = list(X_train.columns)

    natural = feature_drift(X_train, X_test, features)
    shifted = feature_drift(X_train, simulate_shift(X_test), features)

    report = {
        "thresholds": {"stable": "<0.1", "moderate": "0.1-0.2", "significant": ">0.2"},
        "natural_batch": {
            "psi": natural,
            "n_significant": sum(1 for v in natural.values() if v > 0.2),
        },
        "shifted_batch": {
            "psi": shifted,
            "n_significant": sum(1 for v in shifted.values() if v > 0.2),
            "flagged": {f: {"psi": v, "band": _band(v)} for f, v in
                        sorted(shifted.items(), key=lambda kv: kv[1], reverse=True) if v > 0.2},
        },
    }
    (out_dir / "drift.json").write_text(json.dumps(report, indent=2))
    drift_plot(natural, shifted, out_dir / "drift.png")

    print("Drift monitoring — PSI vs training baseline")
    print(f"  Natural test batch : {report['natural_batch']['n_significant']} features flagged (expected ~0)")
    print(f"  Shifted batch      : {report['shifted_batch']['n_significant']} features flagged")
    print("\n  Top drifted features in the shifted batch:")
    for f, info in list(report["shifted_batch"]["flagged"].items())[:6]:
        print(f"    {f:<28} PSI {info['psi']:.3f}  ({info['band']})")
    print(f"\nSaved {out_dir}/drift.json and {out_dir}/drift.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    main(args.data, args.out)
