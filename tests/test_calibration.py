"""Expected Calibration Error (src/calibrate.py)."""
import numpy as np
import pytest

from src.calibrate import expected_calibration_error as ece


def test_perfectly_calibrated_bins_give_zero():
    # Scored 0.2: 2 of 10 default. Scored 0.75: 3 of 4 default.
    y_prob = [0.2] * 10 + [0.75] * 4
    y_true = [1, 1] + [0] * 8 + [1, 1, 1, 0]
    assert ece(y_true, y_prob) == pytest.approx(0.0)


def test_overconfident_model_has_known_ece():
    # Everyone scored 0.9, but only half default -> gap of 0.4.
    assert ece([1, 0] * 50, [0.9] * 100) == pytest.approx(0.4)


def test_ece_is_weighted_by_bin_size():
    # 75 rows with gap 0.1 and 25 rows with gap 0.5 -> 0.75*0.1 + 0.25*0.5 = 0.2
    y_prob = [0.1] * 75 + [0.5] * 25
    y_true = [0] * 75 + [1] * 25
    assert ece(y_true, y_prob) == pytest.approx(0.2)


def test_probability_of_exactly_one_is_binned():
    assert ece([1, 1, 1], [1.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert ece([0, 0], [1.0, 0.0]) == pytest.approx(0.5)


def test_random_scores_on_calibrated_data_are_close_to_zero():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200_000)
    y = rng.uniform(size=p.size) < p
    assert ece(y, p) < 0.01
