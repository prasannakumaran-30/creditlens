"""Population Stability Index (src/drift.py)."""
import numpy as np
import pandas as pd

from src.drift import _band, compute_psi, feature_drift, simulate_shift


def test_identical_distributions_have_zero_psi():
    x = np.random.default_rng(0).normal(size=5_000)
    assert compute_psi(x, x.copy()) == 0.0


def test_same_distribution_new_sample_is_stable():
    rng = np.random.default_rng(1)
    psi = compute_psi(rng.normal(size=20_000), rng.normal(size=20_000))
    assert psi < 0.1


def test_large_mean_shift_is_flagged_significant():
    rng = np.random.default_rng(2)
    psi = compute_psi(rng.normal(size=10_000), rng.normal(loc=1.0, size=10_000))
    assert psi > 0.2
    assert _band(psi) == "significant"


def test_psi_grows_with_shift_size():
    rng = np.random.default_rng(3)
    ref = rng.normal(size=10_000)
    small = compute_psi(ref, rng.normal(loc=0.2, size=10_000))
    big = compute_psi(ref, rng.normal(loc=0.8, size=10_000))
    assert 0 < small < big


def test_nans_are_ignored():
    rng = np.random.default_rng(4)
    ref = rng.normal(size=5_000)
    cur = ref.copy()
    cur[:500] = np.nan
    assert compute_psi(ref, cur) < 0.01


def test_degenerate_inputs_return_zero():
    assert compute_psi(np.ones(1_000), np.zeros(1_000)) == 0.0  # constant reference
    assert compute_psi(np.array([np.nan, np.nan]), np.arange(10.0)) == 0.0  # empty after NaN drop


def test_band_thresholds():
    assert _band(0.05) == "stable"
    assert _band(0.15) == "moderate"
    assert _band(0.25) == "significant"


def test_simulated_shift_is_detected_per_feature():
    rng = np.random.default_rng(5)
    n = 5_000
    df = pd.DataFrame({
        "AMT_INCOME_TOTAL": rng.lognormal(12, 0.5, n),
        "DAYS_BIRTH": -rng.integers(20 * 365, 65 * 365, n).astype(float),
        "EXT_SOURCE_2": rng.uniform(0, 1, n),
        "UNTOUCHED": rng.normal(size=n),
    })
    psi = feature_drift(df, simulate_shift(df), list(df.columns))
    assert psi["UNTOUCHED"] == 0.0
    for f in ("AMT_INCOME_TOTAL", "DAYS_BIRTH", "EXT_SOURCE_2"):
        assert psi[f] > 0.2, f
