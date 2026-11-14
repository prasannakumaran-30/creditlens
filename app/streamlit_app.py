"""
CreditLens — Explainable Credit Risk for Thin-File Borrowers
Clean minimal frontend — fully native Streamlit (no iframes).

Run:  streamlit run app/streamlit_app.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# ── Paths ────────────────────────────────────────────────────────────────────
MODEL_PATH = Path("models/lightgbm.joblib")
METRICS_PATH = Path("models/metrics.json")
FAIRNESS_PATH = Path("reports/fairness.json")
AUDIT_PATH = Path("reports/audit.json")

ACTIONABLE_FEATURES = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
]

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditLens",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&display=swap');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Reset ── */
.stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background: #ffffff !important;
    color: #171717;
}
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

.block-container {
    max-width: 960px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
}

/* ── Override Streamlit's red slider → peacock ── */
.stSlider > div > div > div[role="slider"] {
    background-color: #0A6C74 !important;
    border-color: #0A6C74 !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #0A6C74 !important;
    border-color: #0A6C74 !important;
}
/* Slider track fill (the colored part) */
div[data-baseweb="slider"] div[style*="background-color"] {
    background-color: #0A6C74 !important;
}
/* Thumb value text */
.stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] {
    color: #0A6C74 !important;
}

/* ── Peacock buttons ── */
.stButton > button {
    background: #0A6C74 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.75rem 2rem !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: -0.2px !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: #064E54 !important;
    box-shadow: 0 4px 12px rgba(10,108,116,0.18) !important;
}
.stButton > button:active {
    transform: scale(0.98) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0; border-bottom: 1px solid #e5e5e5; background: transparent;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 0; color: #a3a3a3; font-weight: 500; font-size: 0.88rem;
    padding: 12px 24px; border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: #171717 !important;
    border-bottom: 2px solid #171717 !important;
    background: transparent !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #fafafa;
    border-right: 1px solid #e5e5e5;
}

/* ═══ Custom component classes ═══ */

/* ── Demo header (matches static/index.html branding) ── */
.cl-demo-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 0 1.25rem; border-bottom: 1px solid #f0ebe3;
    margin-bottom: 2.25rem;
}
.cl-demo-logo {
    display: flex; align-items: center; gap: 0.55rem;
    font-size: 1.05rem; font-weight: 700; color: #171715;
    letter-spacing: -0.3px;
}
.cl-back {
    color: #0A6C74 !important; font-size: 0.85rem; font-weight: 600;
    text-decoration: none !important;
}
.cl-back:hover { color: #064E54 !important; }
.cl-demo-hero { margin-bottom: 2.25rem; }
.cl-demo-hero h1 {
    font-family: 'DM Serif Display', serif;
    font-size: clamp(2rem, 5vw, 3rem); font-weight: 400;
    color: #171715; letter-spacing: -0.01em; line-height: 1.05;
    margin: 0 0 0.75rem;
}
.cl-demo-hero p {
    font-size: 1.05rem; color: #4A4540; line-height: 1.6;
    max-width: 560px; margin: 0;
}

.cl-nav {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 0 1.25rem; border-bottom: 1px solid #f0f0f0;
    margin-bottom: 2.5rem;
}
.cl-logo {
    display: flex; align-items: center; gap: 0.55rem;
    font-size: 1rem; font-weight: 700; color: #171717;
    letter-spacing: -0.3px;
}
.cl-logo-mark {
    width: 26px; height: 26px;
    background: #0A6C74; border-radius: 6px;
    display: inline-flex; align-items: center; justify-content: center;
    color: white; font-size: 0.72rem; font-weight: 800;
}
.cl-nav-links { display: flex; gap: 2rem; }
.cl-nav-links span {
    color: #a3a3a3; font-size: 0.82rem; font-weight: 500; cursor: default;
}

.cl-hero { margin-bottom: 2.5rem; }
.cl-hero-label {
    font-size: 0.7rem; font-weight: 600; color: #a3a3a3;
    text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 0.8rem;
}
.cl-hero h1 {
    font-size: 2.8rem; font-weight: 800; line-height: 1.08;
    letter-spacing: -1.5px; color: #171717; margin: 0 0 0.9rem;
    max-width: 600px;
}
.cl-hero p {
    font-size: 1.05rem; color: #525252; line-height: 1.65;
    max-width: 540px; margin: 0;
}

.cl-stats {
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 1px; background: #e5e5e5;
    border: 1px solid #e5e5e5; border-radius: 10px;
    overflow: hidden; margin-bottom: 2.5rem;
}
.cl-stat { background: #fff; padding: 1.25rem; text-align: center; }
.cl-stat-val {
    font-size: 1.6rem; font-weight: 800; color: #171717;
    letter-spacing: -0.5px;
    font-family: 'JetBrains Mono', monospace;
}
.cl-stat-lbl {
    font-size: 0.65rem; color: #a3a3a3; text-transform: uppercase;
    letter-spacing: 0.8px; margin-top: 0.15rem; font-weight: 500;
}

.cl-div { height: 1px; background: #f0f0f0; margin: 2rem 0; }

.cl-label {
    font-size: 0.7rem; font-weight: 600; color: #a3a3a3;
    text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 1.25rem;
}

.cl-features {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 1.25rem; margin-bottom: 1.5rem;
}
.cl-feat {
    border: 1px solid #e5e5e5; border-radius: 10px;
    padding: 1.5rem; transition: border-color 0.2s;
}
.cl-feat:hover { border-color: #a3a3a3; }
.cl-feat-num {
    font-size: 0.72rem; font-weight: 600; color: #a3a3a3;
    font-family: 'JetBrains Mono', monospace; margin-bottom: 0.5rem;
}
.cl-feat h3 {
    font-size: 0.95rem; font-weight: 700; color: #171717;
    margin: 0 0 0.35rem; letter-spacing: -0.2px;
}
.cl-feat p {
    font-size: 0.82rem; color: #737373; line-height: 1.55; margin: 0;
}

.cl-sh {
    font-size: 1.6rem; font-weight: 700; letter-spacing: -0.8px;
    color: #171717; margin: 0 0 0.25rem;
}
.cl-ss { font-size: 0.9rem; color: #737373; margin: 0 0 1.75rem; }

.cl-pipeline {
    display: grid; grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem; margin-bottom: 1.5rem;
}
.cl-pipe { text-align: center; padding: 1.25rem 0.75rem; }
.cl-pipe-num {
    width: 30px; height: 30px;
    border: 2px solid #e5e5e5; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.78rem; font-weight: 700; color: #171717;
    margin-bottom: 0.65rem;
}
.cl-pipe h4 {
    font-size: 0.85rem; font-weight: 700; color: #171717;
    margin: 0 0 0.25rem;
}
.cl-pipe p { font-size: 0.75rem; color: #737373; line-height: 1.5; margin: 0; }

.cl-results {
    display: grid; grid-template-columns: repeat(2, 1fr);
    gap: 1px; background: #e5e5e5;
    border: 1px solid #e5e5e5; border-radius: 10px;
    overflow: hidden; margin-bottom: 1.5rem;
}
.cl-res {
    background: #fff; padding: 0.85rem 1.25rem;
    display: flex; justify-content: space-between; align-items: center;
}
.cl-res-label { font-size: 0.82rem; color: #525252; }
.cl-res-vals { display: flex; gap: 1rem; align-items: baseline; }
.cl-res-base { font-size: 0.78rem; color: #a3a3a3; }
.cl-res-best {
    font-size: 0.95rem; font-weight: 700; color: #171717;
    font-family: 'JetBrains Mono', monospace;
}

.cl-lim {
    display: flex; gap: 0.6rem; margin-bottom: 0.5rem;
    font-size: 0.82rem; color: #525252; line-height: 1.4;
}
.cl-lim-dot {
    width: 4px; height: 4px; min-width: 4px;
    background: #d4d4d4; border-radius: 50%; margin-top: 0.4rem;
}

.cl-tech { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.75rem 0 1.5rem; }
.cl-pill {
    border: 1px solid #e5e5e5; border-radius: 100px;
    padding: 5px 14px; font-size: 0.75rem; font-weight: 500; color: #525252;
}

.cl-foot {
    border-top: 1px solid #f0f0f0; padding: 1.25rem 0 0;
    text-align: center; font-size: 0.72rem; color: #a3a3a3;
}

/* ═══ Assessment section ═══ */

.ig {
    font-size: 0.7rem; font-weight: 600; color: #a3a3a3;
    text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 0.75rem;
}

.mc {
    border: 1px solid #e5e5e5; border-radius: 10px;
    padding: 1rem; text-align: center;
}
.mc .mc-l {
    font-size: 0.65rem; color: #a3a3a3; text-transform: uppercase;
    letter-spacing: 0.8px; font-weight: 500; margin-bottom: 0.2rem;
}
.mc .mc-v {
    font-size: 1.4rem; font-weight: 700; color: #171717;
    letter-spacing: -0.5px; margin: 0;
}
.mc .mc-s {
    font-size: 0.68rem; color: #a3a3a3;
    font-family: 'JetBrains Mono', monospace; margin-top: 0.15rem;
}

.rc { border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 0.75rem; }
.rc-g { background: #f0fdf4; border: 1px solid #bbf7d0; }
.rc-r { background: #fef2f2; border: 1px solid #fecaca; }
.rc-y { background: #fffbeb; border: 1px solid #fde68a; }

.rr {
    display: flex; align-items: center;
    padding: 0.55rem 0.75rem; border-radius: 6px;
    margin-bottom: 0.3rem; font-size: 0.85rem;
}
.rr:hover { background: #fafafa; }
.rr-risk { border-left: 2px solid #dc2626; }
.rr-safe { border-left: 2px solid #16a34a; }
.rr .rr-f { font-weight: 600; min-width: 200px; color: #171717; }
.rr .rr-d { color: #737373; font-size: 0.8rem; }
.rr .rr-i {
    margin-left: auto; color: #a3a3a3;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
}

.disc {
    background: #fafafa; border: 1px solid #e5e5e5;
    border-radius: 8px; padding: 0.75rem 1rem;
    font-size: 0.72rem; color: #737373;
    margin-top: 1.25rem; line-height: 1.5;
}

.sb {
    border: 1px solid #e5e5e5; border-radius: 8px;
    padding: 0.6rem 0.75rem; margin-bottom: 0.35rem;
}
.sb .sb-l {
    font-size: 0.6rem; color: #a3a3a3; text-transform: uppercase;
    letter-spacing: 0.7px; font-weight: 500;
}
.sb .sb-v { font-size: 0.9rem; font-weight: 600; color: #171717; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DEMO HEADER — this app is ONLY the interactive demo.
# The full landing page lives in static/index.html (served at localhost:5000).
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="cl-demo-head">
    <a class="cl-back" href="http://localhost:5000">← Back to site</a>
    <div class="cl-demo-logo">
        <span class="cl-logo-mark">C</span> CreditLens
    </div>
</div>
<div class="cl-demo-hero">
    <h1>Try it yourself.</h1>
    <p>Enter an applicant's details below. Get a risk score, the top factors
    behind it, and the smallest change that would flip the decision.</p>
</div>
""", unsafe_allow_html=True)


# ── Cached loaders ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(load_model())


# ── Helpers ──────────────────────────────────────────────────────────────────
def _top_reasons(shap_values, feature_names, k=5):
    row = pd.Series(shap_values, index=feature_names)
    order = row.abs().sort_values(ascending=False).index[:k]
    return [
        {
            "feature": f.replace("_", " ").title(),
            "impact": round(float(abs(row[f])), 4),
            "direction": "risk" if row[f] > 0 else "safe",
        }
        for f in order
    ]


def _find_counterfactual(model, X_row, threshold=0.5):
    base_prob = model.predict_proba(X_row)[0, 1]
    if base_prob < threshold:
        return None, "Applicant is already below the risk threshold."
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
    return None, "No single feature change within 50% can reduce risk below threshold."


def _metric_card(label, value, sub=""):
    sub_html = f'<p class="mc-s">{sub}</p>' if sub else ""
    st.markdown(
        f'<div class="mc">'
        f'<p class="mc-l">{label}</p>'
        f'<p class="mc-v">{value}</p>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def _sidebar_stat(label, value):
    st.sidebar.markdown(
        f'<div class="sb">'
        f'<div class="sb-l">{label}</div>'
        f'<div class="sb-v">{value}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("**Model Metrics**")
if METRICS_PATH.exists():
    _m = json.loads(METRICS_PATH.read_text())
    _lgbm = _m.get("lightgbm", {})
    _base = _m.get("logistic_baseline", {})
    _sidebar_stat("LightGBM ROC-AUC", _lgbm.get("all", {}).get("roc_auc", "N/A"))
    _sidebar_stat("Baseline ROC-AUC", _base.get("all", {}).get("roc_auc", "N/A"))
    _sidebar_stat("Thin-File AUC", _lgbm.get("thin_file", {}).get("roc_auc", "N/A"))

st.sidebar.markdown("---")
st.sidebar.markdown("**Fairness**")
if FAIRNESS_PATH.exists():
    _f = json.loads(FAIRNESS_PATH.read_text())
    _gaps = _f.get("gaps", {})
    _mit = _f.get("mitigation_equal_opportunity", {})
    _sidebar_stat("FNR Gap (before)", f"{_gaps.get('fnr_gap', 0):.1%}")
    _sidebar_stat("FNR Gap (after)", f"{_mit.get('fnr_gap_after', 0):.1%}")

st.sidebar.markdown("---")
st.sidebar.caption("Demo only · Home Credit public dataset")


# ── Model check ──────────────────────────────────────────────────────────────
if not MODEL_PATH.exists():
    st.error("Model not found. Run `python -m src.train --data data/raw --out models/` first.")
    st.stop()

model = load_model()
explainer = load_explainer()
feature_names = (
    model.feature_names_in_
    if hasattr(model, "feature_names_in_")
    else model.booster_.feature_name()
)


# ── Input form ───────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown('<div class="ig">Financial</div>', unsafe_allow_html=True)
    income = st.number_input("Annual Income (₹)", 10_000, 50_000_000, 300_000, 10_000, format="%d")
    credit = st.number_input("Loan Amount (₹)", 10_000, 50_000_000, 500_000, 10_000, format="%d")
    annuity = st.number_input("Monthly Repayment (₹)", 1_000, 500_000, 25_000, 1_000, format="%d")

with col2:
    st.markdown('<div class="ig">Personal</div>', unsafe_allow_html=True)
    age_years = st.slider("Age (years)", 20, 70, 35)
    employment_years = st.slider("Employment (years)", 0, 45, 5)
    goods_price = st.number_input("Goods Price (₹)", 10_000, 50_000_000, int(credit * 0.9), 10_000, format="%d")

with col3:
    st.markdown('<div class="ig">Credit History</div>', unsafe_allow_html=True)
    ext2 = st.slider("External Score 1", 0.0, 1.0, 0.5, 0.01)
    ext3 = st.slider("External Score 2", 0.0, 1.0, 0.5, 0.01)
    bureau_loans = st.number_input("Prior Bureau Loans", 0, 50, 1)
    bureau_overdue = st.number_input("Overdue Loans", 0, 20, 0)


# ── Build feature vector ─────────────────────────────────────────────────────
row = {f: 0.0 for f in feature_names}
row.update({
    "AMT_INCOME_TOTAL": income,
    "AMT_CREDIT": credit,
    "AMT_ANNUITY": annuity,
    "AMT_GOODS_PRICE": goods_price,
    "DAYS_BIRTH": -age_years * 365,
    "DAYS_EMPLOYED": -employment_years * 365,
    "EXT_SOURCE_2": ext2,
    "EXT_SOURCE_3": ext3,
    "bureau_loan_count": bureau_loans,
    "bureau_overdue_count": bureau_overdue,
    "is_thin_file": 1 if bureau_loans <= 2 else 0,
})
X_input = pd.DataFrame([row])[feature_names]

st.markdown("")
assess = st.button("Assess Credit Risk  →", type="primary", use_container_width=True)

if assess:
    prob = model.predict_proba(X_input)[0, 1]

    if prob < 0.3:
        cls, label = "rc-g", "Low risk — Approve"
    elif prob < 0.5:
        cls, label = "rc-y", "Borderline — Review"
    else:
        cls, label = "rc-r", "High risk — Decline"

    thin = "Yes" if row["is_thin_file"] else "No"

    st.markdown(f"""
    <div class="rc {cls}">
      <div style="font-size:1.1rem;font-weight:700;color:#171717;margin-bottom:0.2rem;">{label}</div>
      <div style="font-size:0.82rem;color:#525252;">
        Default probability: <strong>{prob:.1%}</strong> · Thin-file: <strong>{thin}</strong>
      </div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1: _metric_card("Default Prob.", f"{prob:.1%}", "model output")
    with c2: _metric_card("Decision", label.split("—")[0].strip(), "threshold 50%")
    with c3: _metric_card("Thin-File", thin, f"{bureau_loans} prior loans")
    with c4:
        burden = annuity / max(income / 12, 1)
        _metric_card("Payment/Income", f"{burden:.0%}", "monthly")

    st.markdown('<div class="cl-label" style="margin-top:1.25rem;">Top Risk Factors</div>', unsafe_allow_html=True)

    sv = explainer.shap_values(X_input)
    if isinstance(sv, list):
        sv = sv[1]

    for r in _top_reasons(sv[0], feature_names):
        css = "rr-risk" if r["direction"] == "risk" else "rr-safe"
        arrow = "↑" if r["direction"] == "risk" else "↓"
        desc = "Increases risk" if r["direction"] == "risk" else "Decreases risk"
        st.markdown(
            f'<div class="rr {css}">'
            f'<span class="rr-f">{arrow} {r["feature"]}</span>'
            f'<span class="rr-d">{desc}</span>'
            f'<span class="rr-i">{r["impact"]:.4f}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="cl-label" style="margin-top:1.25rem;">Actionable Suggestion</div>', unsafe_allow_html=True)

    cf, msg = _find_counterfactual(model, X_input)
    if cf:
        st.markdown(f"""
        <div class="rc rc-g">
          <div style="font-weight:600;margin-bottom:0.2rem;">Suggested change</div>
          <div><strong>{cf['change']}</strong></div>
          <div style="color:#525252;margin-top:0.2rem;font-size:0.82rem;">
            Risk: {cf['original_risk']:.1%} → {cf['new_risk']:.1%}
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(
            f'<div class="rc rc-y"><div style="font-size:0.85rem;">{msg}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("""
    <div class="disc">
        ⚠️ Demo only — trained on the Home Credit public dataset.
        Not a production lending system. External scores are simulated via sliders.
    </div>
    """, unsafe_allow_html=True)
