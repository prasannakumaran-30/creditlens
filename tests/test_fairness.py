"""Fairness protocol checks on synthetic data (no Kaggle download needed)."""
import numpy as np
import pandas as pd

from src.fairness import run_audit, split_holdout


def _synthetic(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    gender = pd.Series(rng.choice(["F", "M"], size=n, p=[0.65, 0.35]))
    gender.iloc[:5] = "XNA"
    y = pd.Series((rng.random(n) < np.where(gender == "M", 0.10, 0.07)).astype(int))
    # Score is informative but systematically lower for F defaulters -> higher FNR for F
    score = 0.35 + 0.3 * y + rng.normal(0, 0.15, n) - 0.06 * (gender == "F")
    X = pd.DataFrame({"score": score.clip(0, 1)})
    return X, y, gender


def test_halves_are_disjoint_and_stratified():
    X, y, g = _synthetic()
    keep = g.isin(["F", "M"])
    X_t, X_r, y_t, y_r, g_t, g_r = split_holdout(X[keep], y[keep], g[keep])
    assert set(X_t.index).isdisjoint(X_r.index)
    assert abs(y_t.mean() - y_r.mean()) < 0.005
    assert abs((g_t == "F").mean() - (g_r == "F").mean()) < 0.005


def test_audit_reports_on_held_out_half():
    X, y, g = _synthetic()
    res = run_audit(lambda d: d["score"].to_numpy(), X, y, g)
    assert res["excluded_other_gender"] == 5
    assert res["n_tune"] + res["n_report"] == len(y) - 5
    before = res["report"]["before_mitigation"]
    after = res["report"]["after_mitigation"]
    # Report half is the one the numbers come from
    assert before["overall"]["n"] == res["n_report"]
    # Mitigation should shrink the injected FNR gap on unseen rows
    assert after["gaps"]["fnr_gap"] < before["gaps"]["fnr_gap"]
    lo, hi = after["fnr_gap_f_minus_m_95ci"]
    assert lo <= after["fnr_gap_f_minus_m"] <= hi
    assert set(after["thresholds"]) == {"F", "M"}
