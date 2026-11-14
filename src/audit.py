"""Day 1 data audit: target balance, missingness, thin-file share, leakage screen.
 
Run:  python -m src.audit --data data/raw --out reports/
Writes reports/audit.json and prints a short summary.
"""
import argparse
import json
from pathlib import Path
 
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
 
from src.data import ID_COL, TARGET, build_dataset
 
LEAK_AUC_THRESHOLD = 0.85
 
 
def univariate_auc(df):
    y = df[TARGET]
    scores = {}
    for col in df.select_dtypes("number").columns:
        if col in (TARGET, ID_COL):
            continue
        x = df[col]
        if x.nunique(dropna=True) < 2:
            continue
        x = x.fillna(x.median())
        auc = roc_auc_score(y, x)
        scores[col] = max(auc, 1 - auc)
    return pd.Series(scores).sort_values(ascending=False)
 
 
def main(data_dir, out_dir):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
 
    df = build_dataset(data_dir)
 
    missing = df.isna().mean().sort_values(ascending=False)
    aucs = univariate_auc(df)
 
    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "target_positive_rate": round(float(df[TARGET].mean()), 4),
        "thin_file_share": round(float(df["is_thin_file"].mean()), 4),
        "thin_file_default_rate": round(
            float(df.loc[df["is_thin_file"] == 1, TARGET].mean()), 4
        ),
        "non_thin_default_rate": round(
            float(df.loc[df["is_thin_file"] == 0, TARGET].mean()), 4
        ),
        "top_missing_rates": {
            k: round(float(v), 4) for k, v in missing.head(15).items()
        },
        "top_univariate_auc": {
            k: round(float(v), 4) for k, v in aucs.head(15).items()
        },
        "leakage_flags": [k for k, v in aucs.items() if v >= LEAK_AUC_THRESHOLD],
    }
 
    (out_dir / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
 
    if report["leakage_flags"]:
        print(
            "\nWARNING: check these features timing before modeling:",
            report["leakage_flags"],
        )
 
 
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    main(args.data, args.out)