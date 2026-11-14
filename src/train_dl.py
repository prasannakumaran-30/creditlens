"""
Deep-learning model for thin-file credit risk — a tabular neural network,
compared head-to-head with the LightGBM gradient-boosting model.

Why both: gradient-boosted trees usually win on tabular data, but showing the
comparison (and *why*) is the point. The NN uses batch-norm + dropout, handles
the ~8% class imbalance with a weighted loss, and early-stops on validation AUC.

Run:
  python -m src.train_dl --data data/raw --out reports
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import build_dataset, split
from src.train import build_lgbm, evaluate_with_subgroups

torch.manual_seed(42)
np.random.seed(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TabularMLP(nn.Module):
    """A straightforward feed-forward net for tabular features."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _metrics(y, proba):
    return {
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "pr_auc": round(average_precision_score(y, proba), 4),
    }


def train_nn(Xtr, ytr, Xva, yva, in_dim, epochs=40, patience=6):
    model = TabularMLP(in_dim).to(DEVICE)
    # weight the positive (default) class by its rarity
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    train_dl = DataLoader(
        TensorDataset(torch.tensor(Xtr, dtype=torch.float32),
                      torch.tensor(ytr, dtype=torch.float32)),
        batch_size=1024, shuffle=True,
    )
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)

    best_auc, best_state, wait = 0.0, None, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_proba = torch.sigmoid(model(Xva_t)).cpu().numpy()
        auc = roc_auc_score(yva, va_proba)
        if auc > best_auc:
            best_auc, best_state, wait = auc, {k: v.cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
        print(f"  epoch {epoch+1:2d}  val ROC-AUC {auc:.4f}  (best {best_auc:.4f})")

    model.load_state_dict(best_state)
    return model


def main(data_dir: str, out_dir: str):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(data_dir)
    X_train, X_test, y_train, y_test = split(df)
    X_train = X_train.select_dtypes("number")
    X_test = X_test[X_train.columns]
    thin_test = (X_test["is_thin_file"] == 1).values

    # carve a validation slice out of train for early stopping
    n_val = int(0.15 * len(X_train))
    X_tr, X_va = X_train.iloc[n_val:], X_train.iloc[:n_val]
    y_tr, y_va = y_train.iloc[n_val:], y_train.iloc[:n_val]

    # preprocess (NNs need no-NaN, scaled inputs)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    Xtr = sc.fit_transform(imp.fit_transform(X_tr))
    Xva = sc.transform(imp.transform(X_va))
    Xte = sc.transform(imp.transform(X_test))

    print(f"Training neural net on {DEVICE} — {Xtr.shape[1]} features, {len(Xtr):,} rows")
    model = train_nn(Xtr, y_tr.values, Xva, y_va.values, in_dim=Xtr.shape[1])

    model.eval()
    with torch.no_grad():
        nn_proba = torch.sigmoid(model(torch.tensor(Xte, dtype=torch.float32, device=DEVICE))).cpu().numpy()

    nn_result = {"all": _metrics(y_test, nn_proba), "n": int(len(y_test))}
    if thin_test.sum() > 0:
        nn_result["thin_file"] = _metrics(y_test[thin_test], nn_proba[thin_test])

    # LightGBM for comparison (trees handle NaN + scale on their own)
    print("Training LightGBM for comparison…")
    lgbm = build_lgbm().fit(X_train, y_train)
    lgbm_result = evaluate_with_subgroups(lgbm, X_test, y_test)

    comparison = {"neural_net": nn_result, "lightgbm": lgbm_result}
    (out_dir / "dl_comparison.json").write_text(json.dumps(comparison, indent=2))

    print("\n=== Model comparison (test set) ===")
    print(f"{'Metric':<22}{'Neural Net':>12}{'LightGBM':>12}")
    for grp in ["all", "thin_file"]:
        if grp in nn_result and grp in lgbm_result:
            for m in ["roc_auc", "pr_auc"]:
                label = f"{grp} {m}"
                print(f"{label:<22}{nn_result[grp][m]:>12}{lgbm_result[grp][m]:>12}")
    print(f"\nSaved {out_dir}/dl_comparison.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="reports")
    args = p.parse_args()
    main(args.data, args.out)
