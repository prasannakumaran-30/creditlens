# CreditLens — Explainable Credit Risk for Thin-File Borrowers

Predicts default risk for applicants with little or no credit history, explains
every decision, audits itself for bias, and monitors for data drift. Trained on
the public Home Credit dataset (307,511 applicants, 8.07% default rate).

<a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="CreditLens tour: the landing page, the applicant demo moving from low to high risk, calibration, fairness and drift sections" width="800"></a>

*21-second tour. [Full video with sound](docs/media/demo.mp4).*

> Not a production lending system. Built on public Kaggle data to demonstrate the
> full ML lifecycle — modeling, calibration, explainability, fairness, and monitoring.

## Why

Many first-time borrowers, gig workers, and people in smaller towns have thin
credit files. Lenders often reject them even when they would repay. A model that
works with thin files can widen access — but only if its decisions can be
explained and it doesn't discriminate.

## Results

Hold-out test set (61,503 applicants), stratified split.

| Model | ROC-AUC (all) | ROC-AUC (thin-file) | PR-AUC (all) | PR-AUC (thin-file) |
|-------|:---:|:---:|:---:|:---:|
| Logistic baseline | 0.7568 | 0.7313 | 0.2388 | 0.2498 |
| **LightGBM** | **0.7738** | **0.7567** | **0.2679** | **0.2891** |
| Neural net (PyTorch) | 0.7576 | 0.7314 | 0.2422 | 0.2641 |

- **Gradient boosting wins.** The tabular neural net trains cleanly but LightGBM
  outperforms it — the expected result on tabular data.
- **Calibration matters.** Raw probabilities were badly miscalibrated by the
  `class_weight="balanced"` training. Isotonic calibration cut **Expected
  Calibration Error from 0.307 to 0.0019** and Brier score from 0.180 to 0.067,
  so a predicted "30%" now means a real 30%.
- **Fairness.** At the default threshold the model misses more defaulters among
  women than men: the false-negative-rate (FNR) gap is **5.6pp** (95% CI 1.9 to
  9.2pp), and approval rates differ by 7.4pp. Equal-opportunity thresholds, fit on
  one half of the test set and scored on the other, bring the FNR gap to **1.2pp**
  (95% CI -4.9 to +2.5pp, not distinguishable from zero) and the approval gap to
  0.9pp, with overall approval moving only from 70.1% to 69.9%. Scored on the rows
  they were tuned on, the same thresholds would show 0.26pp, which is why tuning
  and reporting use separate rows.

## What's in it

- **Explainable predictions** — SHAP TreeExplainer gives the top-5 factors behind
  every score.
- **Plain-English explanations** — an LLM layer (Gemini, with a template fallback)
  turns the SHAP output into an adverse-action-style explanation.
- **Counterfactuals** — the smallest realistic change that would flip a decline.
- **Probability calibration** — isotonic regression + reliability diagram.
- **Fairness audit** — approval-rate, TPR, FPR, and FNR gaps by gender, with
  equal-opportunity mitigation tuned and evaluated on separate halves of the
  test set, and bootstrap confidence intervals on the gap.
- **Drift monitoring** — Population Stability Index (PSI) per feature, on a live page.
- **Web app** — a product landing page, an interactive demo, and a drift monitor,
  all served by one FastAPI server.

## Architecture

```
data/raw  →  src/data.py        load, join bureau/previous/payment tables, engineer features
          →  src/train.py       logistic baseline + LightGBM
          →  src/calibrate.py   isotonic calibration + reliability diagram
          →  src/train_dl.py    PyTorch tabular NN, compared to LightGBM
          →  src/explain.py     SHAP values + counterfactuals
          →  src/llm_explain.py plain-English explanations (Gemini / template)
          →  src/fairness.py    group metrics, gap report, threshold mitigation
          →  src/drift.py       PSI drift report
          →  server.py          FastAPI: / , /demo , /monitor , /api/predict , /api/drift
          →  static/            index.html (landing), demo.html, monitor.html
```

## Run

```bash
pip install -r requirements.txt

# 1. get the data: download Home Credit Default Risk from Kaggle into data/raw/

# 2. train, calibrate, compare, and build the drift report
python -m src.train     --data data/raw --out models
python -m src.calibrate --data data/raw --out models
python -m src.train_dl  --data data/raw --out reports
python -m src.drift     --data data/raw --out reports
python -m src.fairness  --model models/lightgbm.joblib --data data/raw --out reports

# 3. run the app  →  http://localhost:8000
python server.py
```

Open `/` for the landing page, `/demo` for the interactive risk assessment, and
`/monitor` for the drift dashboard.

The demo scores applicants with the calibrated model
(`models/lightgbm_calibrated.joblib`), so the probability it shows is an estimate
of default likelihood. `src/calibrate.py` also writes `models/cutoffs.json`:
approve below the training default rate (8.1%), decline at twice it or more
(16.2%), review in between. On the held-out test set that approves 66.8% of
applicants (3.5% of whom default), reviews 19.8% (11.4% default) and declines
13.5% (26.1% default). Fields the form doesn't collect are passed to the model as missing, not 0.

Optional: set `GEMINI_API_KEY` to get LLM-written explanations instead of the
template ones. Without a key, the demo uses the template (no setup needed).

## Tests

```
pip install -r requirements-ci.txt
pytest
```

The suite checks PSI drift scoring, ECE, the counterfactual search, the fairness protocol (thresholds fit on one half of the hold-out set, scored on the other), and runs `/api/predict` end to end against a tiny LightGBM trained on synthetic data, so it needs no Kaggle download. GitHub Actions runs it on every push and pull request.

## Limitations

- Public dataset only — Home Credit Kaggle data, not a real lender.
- External scores (`EXT_SOURCE`) dominate model power.
- Gender is the only protected attribute audited, and the few applicants recorded
  as `XNA` are excluded from it.
- Mitigation uses gender at decision time (a separate threshold per group), which
  may not be permitted in every lending jurisdiction.
- Counterfactuals are limited to four actionable features and a 50% change cap.

## Repo layout

```
creditlens/
├── README.md
├── requirements.txt
├── server.py              # FastAPI app (one port serves everything)
├── run.bat / run.sh
├── data/                  # raw data (gitignored — download from Kaggle)
├── models/                # saved model artifacts (gitignored)
├── reports/               # metrics, calibration, fairness + drift reports
├── src/
│   ├── data.py  train.py  calibrate.py  train_dl.py
│   ├── explain.py  llm_explain.py  fairness.py  drift.py
├── static/
│   ├── index.html  demo.html  monitor.html
└── tests/                 # pytest suite on synthetic data (runs in GitHub Actions)
```

