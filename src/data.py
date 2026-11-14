"""Load, join, and featurize the Home Credit dataset.
 
Thin-file definition: applicants with few prior credit records, counted across
bureau.csv (loans reported by other lenders) and previous_application.csv
(past applications to Home Credit).
 
Leakage rule: every feature is aggregated from records dated BEFORE the current
application (DAYS_* values are negative relative to the application). Nothing
from the loan's own repayment history is used.
"""
from pathlib import Path
 
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
 
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"
THIN_FILE_MAX_PRIOR_RECORDS = 2
 
 
BUREAU_COLS = [
    "SK_ID_CURR",
    "CREDIT_ACTIVE",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_MAX_OVERDUE",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
]
PREV_COLS = ["SK_ID_CURR", "NAME_CONTRACT_STATUS"]
 
 
def _safe_ratio(num, den):
    return (num / den.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
 
 
def load_application(data_dir):
    return pd.read_csv(Path(data_dir) / "application_train.csv")
 
 
def add_bureau_features(app, data_dir):
    bureau = pd.read_csv(Path(data_dir) / "bureau.csv", usecols=BUREAU_COLS)
    bureau["is_active"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    bureau["is_overdue"] = (bureau["CREDIT_DAY_OVERDUE"].fillna(0) > 0).astype(int)
 
    agg = bureau.groupby(ID_COL).agg(
        bureau_loan_count=(ID_COL, "size"),
        bureau_active_count=("is_active", "sum"),
        bureau_overdue_count=("is_overdue", "sum"),
        bureau_max_overdue_amt=("AMT_CREDIT_MAX_OVERDUE", "max"),
        bureau_total_credit=("AMT_CREDIT_SUM", "sum"),
        bureau_total_debt=("AMT_CREDIT_SUM_DEBT", "sum"),
    )
    agg["bureau_debt_to_credit"] = _safe_ratio(
        agg["bureau_total_debt"], agg["bureau_total_credit"]
    )
    agg = agg.drop(columns=["bureau_total_credit", "bureau_total_debt"])
 
    out = app.merge(agg, left_on=ID_COL, right_index=True, how="left")
    out["bureau_loan_count"] = out["bureau_loan_count"].fillna(0)
    return out
 
 
def add_previous_application_features(app, data_dir):
    prev = pd.read_csv(Path(data_dir) / "previous_application.csv", usecols=PREV_COLS)
    prev["is_refused"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype(int)
 
    agg = prev.groupby(ID_COL).agg(
        prev_app_count=(ID_COL, "size"),
        prev_refused_count=("is_refused", "sum"),
    )
    agg["prev_refusal_rate"] = _safe_ratio(
        agg["prev_refused_count"], agg["prev_app_count"]
    )
 
    out = app.merge(agg, left_on=ID_COL, right_index=True, how="left")
    out["prev_app_count"] = out["prev_app_count"].fillna(0)
    out["prev_refused_count"] = out["prev_refused_count"].fillna(0)
    return out
 
 
def flag_thin_file(app):
    app = app.copy()
    prior = app["bureau_loan_count"].fillna(0) + app["prev_app_count"].fillna(0)
    app["is_thin_file"] = (prior <= THIN_FILE_MAX_PRIOR_RECORDS).astype(int)
    return app
 
 
def build_dataset(data_dir):
    app = load_application(data_dir)
    app = add_bureau_features(app, data_dir)
    app = add_previous_application_features(app, data_dir)
    return flag_thin_file(app)
 
 
def split(df, test_size=0.2, seed=42):
    X = df.drop(columns=[TARGET, ID_COL], errors="ignore")
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)