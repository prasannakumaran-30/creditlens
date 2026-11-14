"""Load, join, and featurize the Home Credit dataset.

Thin-file definition: applicants with few prior credit records, counted across
bureau.csv (loans reported by other lenders) and previous_application.csv
(past applications to Home Credit).

Leakage rule: every feature is aggregated from records dated BEFORE the current
application (DAYS_* values are negative relative to the application). Nothing
from the loan's own repayment history is used. The payment-history tables
(installments_payments, POS_CASH_balance, credit_card_balance) describe the
applicant's behaviour on PAST loans, so they are fair game under this rule.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
THIN_FILE_MAX_PRIOR_RECORDS = 2  # tune after EDA; reported as a sensitivity check

BUREAU_COLS = [
    "SK_ID_CURR", "CREDIT_ACTIVE", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_MAX_OVERDUE",
    "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "DAYS_CREDIT",
]
PREV_COLS = ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT"]


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def load_application(data_dir: Path) -> pd.DataFrame:
    return pd.read_csv(data_dir / "application_train.csv")


def add_bureau_features(app: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Aggregate bureau.csv per applicant: counts, overdue history, debt ratio, recency."""
    bureau = pd.read_csv(data_dir / "bureau.csv", usecols=BUREAU_COLS)
    bureau["is_active"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    bureau["is_overdue"] = (bureau["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype(int)

    agg = bureau.groupby(ID_COL).agg(
        bureau_loan_count=(ID_COL, "size"),
        bureau_active_count=("is_active", "sum"),
        bureau_overdue_count=("is_overdue", "sum"),
        bureau_max_overdue_amt=("AMT_CREDIT_MAX_OVERDUE", "max"),
        bureau_total_credit=("AMT_CREDIT_SUM", "sum"),
        bureau_total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
        bureau_mean_credit=("AMT_CREDIT_SUM", "mean"),
        bureau_recent_days=("DAYS_CREDIT", "max"),   # closest to 0 = most recent
        bureau_oldest_days=("DAYS_CREDIT", "min"),
    )
    agg["bureau_debt_to_credit"] = _safe_ratio(agg["bureau_total_debt"], agg["bureau_total_credit"])
    agg["bureau_active_ratio"] = _safe_ratio(agg["bureau_active_count"], agg["bureau_loan_count"])
    agg = agg.drop(columns=["bureau_total_credit", "bureau_total_debt"])

    out = app.merge(agg, left_on=ID_COL, right_index=True, how="left")
    # No bureau records means no reported loans: that is itself the thin-file signal.
    out["bureau_loan_count"] = out["bureau_loan_count"].fillna(0)
    return out


def add_previous_application_features(app: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Aggregate previous_application.csv: counts, refusal/approval rate, amount stats."""
    prev = pd.read_csv(data_dir / "previous_application.csv", usecols=PREV_COLS)
    prev["is_refused"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
    prev["is_approved"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype(int)

    agg = prev.groupby(ID_COL).agg(
        prev_app_count=(ID_COL, "size"),
        prev_refused_count=("is_refused", "sum"),
        prev_approved_count=("is_approved", "sum"),
        prev_mean_application=("AMT_APPLICATION", "mean"),
        prev_mean_credit=("AMT_CREDIT", "mean"),
    )
    agg["prev_refusal_rate"] = _safe_ratio(agg["prev_refused_count"], agg["prev_app_count"])
    agg["prev_approval_rate"] = _safe_ratio(agg["prev_approved_count"], agg["prev_app_count"])
    agg["prev_credit_to_application"] = _safe_ratio(agg["prev_mean_credit"], agg["prev_mean_application"])

    out = app.merge(agg, left_on=ID_COL, right_index=True, how="left")
    out["prev_app_count"] = out["prev_app_count"].fillna(0)
    out["prev_refused_count"] = out["prev_refused_count"].fillna(0)
    out["prev_approved_count"] = out["prev_approved_count"].fillna(0)
    return out


def add_installments_features(app: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Payment behaviour on past loans: lateness and under/over-payment.
    Optional — skipped if installments_payments.csv is absent."""
    path = data_dir / "installments_payments.csv"
    if not path.exists():
        return app
    cols = ["SK_ID_CURR", "AMT_INSTALMENT", "AMT_PAYMENT",
            "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"]
    inst = pd.read_csv(path, usecols=cols)
    # positive days_late = paid after it was due
    inst["days_late"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["is_late"] = (inst["days_late"] > 0).astype(int)
    inst["payment_ratio"] = _safe_ratio(inst["AMT_PAYMENT"], inst["AMT_INSTALMENT"])

    agg = inst.groupby(ID_COL).agg(
        inst_count=(ID_COL, "size"),
        inst_late_rate=("is_late", "mean"),
        inst_avg_days_late=("days_late", lambda s: s.clip(lower=0).mean()),
        inst_mean_payment_ratio=("payment_ratio", "mean"),
    )
    out = app.merge(agg, left_on=ID_COL, right_index=True, how="left")
    return out


def add_pos_cash_features(app: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Days-past-due on past POS/cash loans. Optional — skipped if file absent."""
    path = data_dir / "POS_CASH_balance.csv"
    if not path.exists():
        return app
    pos = pd.read_csv(path, usecols=["SK_ID_CURR", "SK_DPD", "SK_DPD_DEF"])
    agg = pos.groupby(ID_COL).agg(
        pos_mean_dpd=("SK_DPD", "mean"),
        pos_max_dpd=("SK_DPD", "max"),
    )
    return app.merge(agg, left_on=ID_COL, right_index=True, how="left")


def add_credit_card_features(app: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Revolving-credit utilisation and arrears. Optional — skipped if file absent."""
    path = data_dir / "credit_card_balance.csv"
    if not path.exists():
        return app
    cc = pd.read_csv(path, usecols=["SK_ID_CURR", "AMT_BALANCE",
                                    "AMT_CREDIT_LIMIT_ACTUAL", "SK_DPD"])
    cc["utilisation"] = _safe_ratio(cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"])
    agg = cc.groupby(ID_COL).agg(
        cc_mean_utilisation=("utilisation", "mean"),
        cc_mean_dpd=("SK_DPD", "mean"),
    )
    return app.merge(agg, left_on=ID_COL, right_index=True, how="left")


def flag_thin_file(app: pd.DataFrame) -> pd.DataFrame:
    """Mark applicants with few prior records across bureau and previous applications."""
    app = app.copy()
    prior = app["bureau_loan_count"].fillna(0) + app["prev_app_count"].fillna(0)
    app["is_thin_file"] = (prior <= THIN_FILE_MAX_PRIOR_RECORDS).astype(int)
    return app


def build_dataset(data_dir: Path) -> pd.DataFrame:
    """Full pipeline: application -> bureau -> previous -> payment history -> thin-file flag."""
    app = load_application(data_dir)
    app = add_bureau_features(app, data_dir)
    app = add_previous_application_features(app, data_dir)
    app = add_installments_features(app, data_dir)   # optional
    app = add_pos_cash_features(app, data_dir)        # optional
    app = add_credit_card_features(app, data_dir)     # optional
    return flag_thin_file(app)


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Stratified split so the ~8% default rate is preserved in both halves."""
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
