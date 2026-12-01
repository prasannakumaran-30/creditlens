"""Smoke tests for the FastAPI app, using a tiny calibrated LightGBM trained on fake data."""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.calibration import CalibratedClassifierCV

import server

FEATURES = server.INPUT_FEATURES + ["SOME_INTERNAL_FEATURE"]


@pytest.fixture
def tiny_model_path(tmp_path):
    """Train a ~1s calibrated LightGBM on synthetic data where low external scores
    mean default, shaped like the model src/calibrate.py saves."""
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(rng.uniform(0, 1, size=(n, len(FEATURES))), columns=FEATURES)
    X["AMT_INCOME_TOTAL"] = rng.uniform(50_000, 500_000, n)
    X["AMT_CREDIT"] = rng.uniform(50_000, 1_000_000, n)
    y = ((X["EXT_SOURCE_2"] + X["EXT_SOURCE_3"]) < 0.8).astype(int)
    base = lgb.LGBMClassifier(n_estimators=20, num_leaves=7, min_child_samples=5, verbose=-1)
    model = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(X, y)
    path = tmp_path / "lightgbm_calibrated.joblib"
    joblib.dump(model, path)
    return path


CUTOFFS = {"approve_below": 0.3, "decline_at": 0.6}


def _reset_server(monkeypatch, model_path, cutoffs_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(server, "MODEL_PATH", model_path)
    monkeypatch.setattr(server, "CUTOFFS_PATH", cutoffs_path)
    for name in ("_model", "_explainers", "_feature_names", "_cutoffs"):
        monkeypatch.setattr(server, name, None)
    return TestClient(server.app)


@pytest.fixture
def client(monkeypatch, tiny_model_path, tmp_path):
    cutoffs_path = tmp_path / "cutoffs.json"
    cutoffs_path.write_text(json.dumps(CUTOFFS))
    return _reset_server(monkeypatch, tiny_model_path, cutoffs_path)


def test_static_pages_are_served():
    c = TestClient(server.app)
    for path in ("/", "/demo", "/monitor"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert "text/html" in r.headers["content-type"]


def test_predict_without_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(server, "_model", None)
    r = TestClient(server.app).post("/api/predict", json={})
    assert r.status_code == 503


def test_predict_returns_a_complete_response(client):
    r = client.post("/api/predict", json={"ext2": 0.1, "ext3": 0.1})
    assert r.status_code == 200
    body = r.json()

    assert 0.0 <= body["probability"] <= 1.0
    assert body["decision_class"] in {"g", "y", "r"}
    assert body["cutoffs"]["approve_below"] == 0.3
    assert body["cutoffs"]["decline_at"] == 0.6
    assert body["cutoffs"]["source"] == "models/cutoffs.json"
    assert body["thin_file"] is True  # default bureau_loans=1
    assert body["payment_income"] == pytest.approx(25_000 / (300_000 / 12))

    factors = body["top_factors"]
    assert 1 <= len(factors) <= 5
    # Explanations only mention fields the applicant actually entered.
    allowed = {f.replace("_", " ").title() for f in server.INPUT_FEATURES}
    assert {f["feature"] for f in factors} <= allowed
    assert all(f["direction"] in {"risk", "safe"} for f in factors)

    assert (body["counterfactual"] is None) != (body["counterfactual_msg"] is None)
    assert body["explanation"]


def test_risk_follows_the_signal_the_model_learned(client):
    risky = client.post("/api/predict", json={"ext2": 0.05, "ext3": 0.05}).json()
    safe = client.post("/api/predict", json={"ext2": 0.95, "ext3": 0.95}).json()
    assert risky["probability"] > safe["probability"]
    assert safe["decision_class"] == "g"
    assert risky["decision_class"] == "r"


def test_decision_bands_follow_the_cutoffs(client):
    for ext in (0.05, 0.3, 0.5, 0.95):
        body = client.post("/api/predict", json={"ext2": ext, "ext3": ext}).json()
        p = body["probability"]
        expected = "g" if p < 0.3 else "y" if p < 0.6 else "r"
        assert body["decision_class"] == expected, (ext, p)


def test_missing_cutoffs_file_falls_back_to_defaults(monkeypatch, tiny_model_path, tmp_path):
    c = _reset_server(monkeypatch, tiny_model_path, tmp_path / "no-cutoffs.json")
    body = c.post("/api/predict", json={}).json()
    assert body["cutoffs"] == server.DEFAULT_CUTOFFS
    assert c.get("/api/meta").json()["cutoffs"] == server.DEFAULT_CUTOFFS


def test_unset_form_fields_are_sent_to_the_model_as_missing(client, monkeypatch):
    seen = {}
    client.post("/api/predict", json={})  # loads the model

    def spy(X):
        seen.setdefault("X", X.copy())
        return real_predict(X)

    real_predict = server._model.predict_proba
    monkeypatch.setattr(server._model, "predict_proba", spy)
    client.post("/api/predict", json={})
    X = seen["X"]
    assert np.isnan(X["SOME_INTERNAL_FEATURE"].iloc[0])
    assert X["AMT_INCOME_TOTAL"].iloc[0] == 300_000


def test_invalid_input_is_rejected(client):
    r = client.post("/api/predict", json={"income": "lots"})
    assert r.status_code == 422
