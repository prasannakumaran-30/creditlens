# Explainable Credit Risk for Thin-File Borrowers

A default-risk prediction system that works on applicants with limited credit history, explains every decision, and audits itself for fairness.

## Problem

Many first-time borrowers, gig workers, and people in smaller towns have little or no formal credit history. Lenders either reject them or charge higher rates. This project builds a model that:

1. **Predicts default probability** using alternative signals (bureau history, past application patterns, debt ratios)
2. **Explains each decision** with the top contributing factors and actionable counterfactuals
3. **Audits fairness** across gender groups and tests a mitigation strategy

> **Disclaimer:** This project uses the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) public dataset. It is **not** a production lending system. Results describe this dataset only.

## Results

### Model Performance

| Model | Overall ROC-AUC | Thin-file ROC-AUC | Overall PR-AUC | Thin-file PR-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7463 | 0.7178 | 0.2281 | 0.2307 |
| **LightGBM** | **0.7615** | **0.7438** | **0.2563** | **0.2691** |

- **Thin-file applicants** (10.6% of the dataset): default rate 9.3% vs 7.9% for non-thin — 17% higher relative risk.
- LightGBM closes the thin-file performance gap from 2.9pp (logistic) to 1.8pp.
- No data leakage detected: highest single-feature AUC is 0.656 (EXT_SOURCE_2).

### Fairness Audit

| Metric | Male | Female | Gap |
|---|---|---|---|
| Approval Rate | 63.9% | 71.6% | 7.7pp |
| False Negative Rate | 29.9% | 36.2% | 6.3pp |
| ROC-AUC | 0.762 | 0.756 | 0.6pp |

**Mitigation:** Adjusting the female decision threshold from 0.50 to 0.45 reduced the FNR gap from 6.3pp to 0.6pp (equal opportunity).

### Top Risk Factors (SHAP)

The model relies most heavily on:
1. External credit scores (EXT_SOURCE_2, EXT_SOURCE_3) — strongest predictors
2. Employment duration (DAYS_EMPLOYED)
3. Bureau overdue history and active credit count
4. Debt-to-credit ratio from bureau records

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/YOUR_USERNAME/thin-file-credit-risk.git
cd thin-file-credit-risk
pip install -r requirements.txt

# 2. Download data from Kaggle into data/raw/
# Requires: application_train.csv, bureau.csv, previous_application.csv

# 3. Run the pipeline
python -m src.audit --data data/raw --out reports/       # Data quality audit
python -m src.train --data data/raw --out models/        # Train models
python -m src.explain --model models/lightgbm.joblib --data data/raw --out reports/   # SHAP explanations
python -m src.fairness --model models/lightgbm.joblib --data data/raw --out reports/  # Fairness audit

# 4. Launch the demo
streamlit run app/streamlit_app.py
```

## Project Structure

```
thin-file-credit-risk/
├── README.md
├── requirements.txt
├── data/raw/              # Kaggle CSV files (gitignored)
├── models/                # Saved model artifacts
│   ├── lightgbm.joblib
│   ├── logistic_baseline.joblib
│   └── metrics.json
├── reports/               # Audit outputs and charts
│   ├── audit.json
│   ├── explanations.json
│   ├── fairness.json
│   ├── shap_summary.png
│   └── fairness_chart.png
├── src/
│   ├── __init__.py
│   ├── data.py            # Data loading, feature engineering, thin-file flag
│   ├── audit.py           # Target balance, missingness, leakage screen
│   ├── train.py           # Logistic baseline and LightGBM training
│   ├── explain.py         # SHAP explanations and counterfactuals
│   └── fairness.py        # Gender fairness audit and mitigation
├── app/
│   └── streamlit_app.py   # Interactive demo
└── .gitignore
```

## Pipeline Details

### Data (src/data.py)
- Loads `application_train.csv` and joins aggregated features from `bureau.csv` and `previous_application.csv`
- Bureau features: loan count, active count, overdue count, max overdue amount, debt-to-credit ratio
- Previous application features: application count, refusal count, refusal rate
- Thin-file flag: applicants with ≤2 total prior records across both sources
- Stratified train/test split preserving the ~8% default rate

### Leakage Prevention
- Every feature comes from data available **before** the loan decision
- No features from the loan's own repayment history are used
- Univariate AUC screen flags any single feature above 0.85 (none found)

### Explainability (src/explain.py)
- Global SHAP summary shows which features matter overall
- Per-applicant explanations: top 5 features pushing the score up or down
- Counterfactuals: smallest change to one actionable feature that would flip the decision
- Limitation: counterfactuals search only income, credit, annuity, and goods price — and only up to 50% change. Extreme-risk applicants may not have a single-feature fix.

### Fairness (src/fairness.py)
- Compares approval rate, TPR, FPR, and FNR across gender groups
- Reports gaps in each metric
- Tests threshold adjustment as mitigation for equal opportunity (equalizing FNR)
- Trade-off is documented: lower threshold for one group increases their approval but may increase false approvals

## Known Limitations

1. **Public dataset only.** Results describe the Home Credit Kaggle data, not any real lender's portfolio.
2. **Gender is the only protected attribute tested.** The dataset does not include clean region, ethnicity, or income-group labels. Region rating is used as a proxy but has limitations.
3. **External scores dominate.** EXT_SOURCE_2 and EXT_SOURCE_3 drive most of the model's power. If these are unavailable for truly thin-file applicants in practice, performance would drop significantly.
4. **Counterfactuals are limited** to a small set of actionable features and a 50% change cap. A production system would use constrained optimization.
5. **No calibration step.** Predicted probabilities may not match actual default rates. Isotonic or Platt calibration should be added before using scores as probabilities.

## Tech Stack

Python · pandas · scikit-learn · LightGBM · SHAP · Streamlit · matplotlib

## License

MIT
