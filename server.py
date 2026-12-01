"""
CreditLens — unified server (FastAPI)

One port serves everything:
  GET  /             → landing page   (static/index.html)
  GET  /demo         → interactive demo (static/demo.html)
  POST /api/predict  → risk score + SHAP factors + counterfactual (JSON)

Run:
  uvicorn server:app --reload --port 8000
  or
  python server.py

Then open http://localhost:8000
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
STATIC = ROOT / "static"
# Scores come from the isotonic-calibrated model (src/calibrate.py), so the
# probability shown in the demo is an actual estimate of default likelihood.
MODEL_PATH = ROOT / "models" / "lightgbm_calibrated.joblib"
CUTOFFS_PATH = ROOT / "models" / "cutoffs.json"
METRICS_PATH = ROOT / "models" / "metrics.json"
FAIRNESS_PATH = ROOT / "reports" / "fairness.json"

ACTIONABLE_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
]

# Fallback decision cutoffs (calibrated default probability) for when
# models/cutoffs.json is missing. src/calibrate.py writes the real ones from the
# training default rate: approve below it, decline at twice it or more.
DEFAULT_CUTOFFS = {"approve_below": 0.08, "decline_at": 0.16, "source": "default"}

# The features the demo form actually collects. We rank explanations among these
# so the "why" references what the applicant entered, not internal columns left at 0.
INPUT_FEATURES = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "EXT_SOURCE_2", "EXT_SOURCE_3",
    "bureau_loan_count", "bureau_overdue_count", "is_thin_file",
]

# ── Load model once at startup (if present) ─────────────────────────────────────
_model = None
_explainers = None
_feature_names = None
_cutoffs = None


def _fold_estimators(model):
    """The LightGBM models inside a CalibratedClassifierCV (one per CV fold)."""
    out = []
    for cc in model.calibrated_classifiers_:
        est = getattr(cc, "estimator", None)  # sklearn >= 1.2
        if est is None:
            est = cc.base_estimator
        out.append(est)
    return out


def _load_cutoffs():
    if CUTOFFS_PATH.exists():
        c = json.loads(CUTOFFS_PATH.read_text())
        return {"approve_below": float(c["approve_below"]),
                "decline_at": float(c["decline_at"]),
                "source": "models/cutoffs.json"}
    return dict(DEFAULT_CUTOFFS)


def _load():
    """Lazy-load model + SHAP explainers. Returns False if model file is missing."""
    global _model, _explainers, _feature_names, _cutoffs
    if _model is not None:
        return True
    if not MODEL_PATH.exists():
        return False
    _model = joblib.load(MODEL_PATH)
    folds = _fold_estimators(_model)
    # TreeExplainer can't read the calibration wrapper, so we explain the fold
    # LightGBM models it averages. Isotonic calibration is monotonic, so the
    # direction and ranking of factors carry over to the calibrated score.
    _explainers = [shap.TreeExplainer(est) for est in folds]
    _feature_names = (
        list(_model.feature_names_in_)
        if hasattr(_model, "feature_names_in_")
        else list(folds[0].booster_.feature_name())
    )
    _cutoffs = _load_cutoffs()
    return True


def _shap_row(X):
    """SHAP values for one row, averaged over the fold models (log-odds units)."""
    vals = []
    for ex in _explainers:
        sv = ex.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:  # (rows, features, classes) in some shap versions
            sv = sv[:, :, 1]
        vals.append(sv[0])
    return np.mean(vals, axis=0)


# ── Prediction helpers (identical logic to the old Streamlit app) ────────────────
def _top_reasons(shap_values, feature_names, k=5, restrict=None):
    from src.llm_explain import friendly_name

    row = pd.Series(shap_values, index=feature_names)
    if restrict:
        row = row[[f for f in restrict if f in row.index]]
    order = row.abs().sort_values(ascending=False).index[:k]
    reasons = []
    for f in order:
        titled = f.replace("_", " ").title()
        reasons.append({
            "feature": titled,
            "label": friendly_name(titled),  # plain-English display name
            "impact": round(float(abs(row[f])), 4),
            "direction": "risk" if row[f] > 0 else "safe",
        })
    return reasons


def _find_counterfactual(model, X_row, threshold):
    """Smallest single change that brings the applicant into the approve band."""
    base_prob = model.predict_proba(X_row)[0, 1]
    if base_prob < threshold:
        return None, "Applicant is already in the low-risk band."
    best = None
    for feat in ACTIONABLE_FEATURES:
        if feat not in X_row.columns:
            continue
        orig = X_row[feat].iloc[0]
        if pd.isna(orig) or orig == 0:
            continue
        for pct in range(5, 55, 5):
            trial = X_row.copy()
            if feat == "AMT_INCOME_TOTAL":
                trial[feat] = orig * (1 + pct / 100)
                verb = "Increase"
            else:
                trial[feat] = orig * (1 - pct / 100)
                verb = "Decrease"
            new_prob = model.predict_proba(trial)[0, 1]
            if new_prob < threshold:
                name = feat.replace("_", " ").title()
                candidate = {
                    "change": f"{verb} {name} by {pct}%",
                    "pct": pct,
                    "original_risk": round(float(base_prob), 4),
                    "new_risk": round(float(new_prob), 4),
                }
                if best is None or pct < best["pct"]:
                    best = candidate
                break
    if best:
        return best, None
    return None, "No single feature change within 50% brings risk into the low-risk band."


# ── Request schema ───────────────────────────────────────────────────────────────
class Applicant(BaseModel):
    income: float = 300_000
    credit: float = 500_000
    annuity: float = 25_000
    goods_price: float = 450_000
    age_years: int = 35
    employment_years: int = 5
    ext2: float = 0.5
    ext3: float = 0.5
    bureau_loans: int = 1
    bureau_overdue: int = 0


# ── App ──────────────────────────────────────────────────────────────────────────
app = FastAPI(title="CreditLens")


@app.get("/")
def landing():
    return FileResponse(STATIC / "index.html")


@app.get("/demo")
def demo():
    return FileResponse(STATIC / "demo.html")


@app.get("/monitor")
def monitor():
    return FileResponse(STATIC / "monitor.html")


@app.get("/api/drift")
def drift():
    """Serve the latest drift report (generated by `python -m src.drift`)."""
    path = ROOT / "reports" / "drift.json"
    if not path.exists():
        return JSONResponse(
            {"ready": False,
             "detail": "No drift report yet. Run: python -m src.drift --data data/raw --out reports"},
            status_code=200,
        )
    return JSONResponse({"ready": True, **json.loads(path.read_text())})


@app.get("/api/meta")
def meta():
    """Model + fairness headline numbers for the demo page."""
    out = {"model_ready": _load()}
    if out["model_ready"]:
        out["cutoffs"] = _cutoffs
    if METRICS_PATH.exists():
        m = json.loads(METRICS_PATH.read_text())
        out["metrics"] = m
    if FAIRNESS_PATH.exists():
        out["fairness"] = json.loads(FAIRNESS_PATH.read_text())
    return out


@app.post("/api/predict")
def predict(a: Applicant):
    if not _load():
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run: python -m src.train --data data/raw --out models/",
        )

    # Build full feature vector. Everything the form doesn't collect is missing
    # (NaN), which LightGBM handles natively, rather than a made-up 0.
    row = {f: np.nan for f in _feature_names}
    row.update({
        "AMT_INCOME_TOTAL": a.income,
        "AMT_CREDIT": a.credit,
        "AMT_ANNUITY": a.annuity,
        "AMT_GOODS_PRICE": a.goods_price,
        "DAYS_BIRTH": -a.age_years * 365,
        "DAYS_EMPLOYED": -a.employment_years * 365,
        "EXT_SOURCE_2": a.ext2,
        "EXT_SOURCE_3": a.ext3,
        "bureau_loan_count": a.bureau_loans,
        "bureau_overdue_count": a.bureau_overdue,
        "is_thin_file": 1 if a.bureau_loans <= 2 else 0,
    })
    X = pd.DataFrame([row])[_feature_names]

    prob = float(_model.predict_proba(X)[0, 1])

    approve_below, decline_at = _cutoffs["approve_below"], _cutoffs["decline_at"]
    if prob < approve_below:
        decision_class, decision_label = "g", "Low risk — Approve"
    elif prob < decline_at:
        decision_class, decision_label = "y", "Borderline — Review"
    else:
        decision_class, decision_label = "r", "High risk — Decline"

    thin_file = bool(row["is_thin_file"])
    burden = a.annuity / max(a.income / 12, 1)

    # SHAP
    top_factors = _top_reasons(_shap_row(X), _feature_names, restrict=INPUT_FEATURES)

    cf, msg = _find_counterfactual(_model, X, threshold=approve_below)

    result = {
        "probability": prob,
        "decision_class": decision_class,
        "decision_label": decision_label,
        "cutoffs": _cutoffs,
        "thin_file": thin_file,
        "bureau_loans": a.bureau_loans,
        "payment_income": burden,
        "top_factors": top_factors,
        "counterfactual": cf,
        "counterfactual_msg": msg,
    }

    # plain-English explanation (Gemini if GEMINI_API_KEY set, else template)
    from src.llm_explain import generate_explanation
    result["explanation"] = generate_explanation(result)

    return JSONResponse(result)


# Serve any other static assets (favicon, future files) under /static
app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    print("\n  CreditLens — http://localhost:8000\n")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
