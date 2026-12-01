"""Counterfactual search in the API (server.py) and the offline report (src/explain.py)."""
import numpy as np
import pandas as pd

import server
from src.explain import find_counterfactual


class RatioModel:
    """Fake model: risk = credit / (4 * income), capped to [0, 1].

    With income 100k and credit 240k the risk is 0.6. Cutting credit by 20% gives
    0.48, while income has to rise 25% to get below 0.5 (a 20% rise lands exactly
    on 0.5). So the smallest fix is "decrease credit by 20%".
    """

    def predict_proba(self, X):
        p = np.clip(X["AMT_CREDIT"].to_numpy() / (4 * X["AMT_INCOME_TOTAL"].to_numpy()), 0, 1)
        return np.column_stack([1 - p, p])


def row(income=100_000.0, credit=240_000.0, **extra):
    return pd.DataFrame([{"AMT_INCOME_TOTAL": income, "AMT_CREDIT": credit, **extra}])


def test_server_picks_the_smallest_change():
    cf, msg = server._find_counterfactual(RatioModel(), row(), threshold=0.5)
    assert msg is None
    assert cf["change"] == "Decrease Amt Credit by 20%"
    assert cf["pct"] == 20
    assert cf["original_risk"] == 0.6
    assert cf["new_risk"] == 0.48


def test_server_ignores_features_the_model_does_not_respond_to():
    # Annuity is actionable but doesn't move this model; the answer must not change.
    cf, _ = server._find_counterfactual(RatioModel(), row(AMT_ANNUITY=20_000.0), threshold=0.5)
    assert cf["change"] == "Decrease Amt Credit by 20%"


def test_server_low_risk_applicant_needs_no_change():
    cf, msg = server._find_counterfactual(RatioModel(), row(credit=100_000.0), threshold=0.5)
    assert cf is None
    assert "already in the low-risk band" in msg


def test_server_reports_when_no_single_change_is_enough():
    # Risk is capped at 1.0 (credit 10x income), so no change of 50% or less helps.
    cf, msg = server._find_counterfactual(RatioModel(), row(credit=1_000_000.0), threshold=0.5)
    assert cf is None
    assert "No single feature change" in msg


def test_server_skips_zero_and_missing_values():
    # Credit is NaN so it can't be scaled; only income is left, which needs 25%.
    class IncomeOnly:
        def predict_proba(self, X):
            p = np.clip(0.6 * 100_000 / X["AMT_INCOME_TOTAL"].to_numpy(), 0, 1)
            return np.column_stack([1 - p, p])

    cf, _ = server._find_counterfactual(IncomeOnly(), row(credit=np.nan), threshold=0.5)
    assert cf["change"] == "Increase Amt Income Total by 25%"


def test_report_version_matches_server():
    X = pd.concat([row(), row(credit=100_000.0)], ignore_index=True)
    cf = find_counterfactual(RatioModel(), X, idx=0)
    assert cf["feature"] == "AMT_CREDIT"
    assert cf["change_pct"] == -20
    assert cf["new_value"] == 192_000.0
    assert find_counterfactual(RatioModel(), X, idx=1) == {
        "message": "Applicant is already below the risk threshold."
    }


def test_server_uses_the_threshold_it_is_given():
    # A stricter approve cutoff (0.4) needs a bigger cut: 240k * 0.65 / 400k = 0.39.
    cf, _ = server._find_counterfactual(RatioModel(), row(), threshold=0.4)
    assert cf["change"] == "Decrease Amt Credit by 35%"
