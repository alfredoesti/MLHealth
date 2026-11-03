import numpy as np

from amr_maldi.metrics import evaluate, expected_calibration_error, sensitivity_at_specificity


def test_perfect_classifier():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.1, 0.9, 1.0])
    m = evaluate(y, p)
    assert m["auroc"] == 1.0
    assert m["auprc"] == 1.0
    assert sensitivity_at_specificity(y, p, 0.9) == 1.0


def test_ece_is_zero_when_calibrated():
    y = np.array([1, 1, 1, 0])  # 75% positives
    p = np.full(4, 0.75)
    assert expected_calibration_error(y, p) == 0.0


def test_ece_detects_overconfidence():
    y = np.array([1, 0, 1, 0])
    p = np.full(4, 0.99)
    assert expected_calibration_error(y, p) > 0.4
