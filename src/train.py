"""Train a logistic baseline and a LightGBM model, then save both."""
import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data import build_dataset, split


def build_baseline():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def build_lgbm():
    return lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
    )


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
    }


def evaluate_with_subgroups(model, X, y):
    """Overall metrics plus the thin-file subgroup, which is what this project is about."""
    result = {"all": evaluate(model, X, y), "n": int(len(y)), "default_rate": round(float(y.mean()), 4)}
    thin = X["is_thin_file"] == 1
    if thin.sum() > 0 and y[thin].nunique() == 2:
        result["thin_file"] = evaluate(model, X[thin], y[thin])
        result["thin_file_n"] = int(thin.sum())
    return result


def main(data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(data_dir)
    X_train, X_test, y_train, y_test = split(df)
    X_train = X_train.select_dtypes("number")
    X_test = X_test[X_train.columns]

    results = {}
    for name, builder in {"logistic_baseline": build_baseline, "lightgbm": build_lgbm}.items():
        model = builder().fit(X_train, y_train)
        results[name] = evaluate_with_subgroups(model, X_test, y_test)
        joblib.dump(model, out_dir / f"{name}.joblib")

    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    main(args.data, args.out)
