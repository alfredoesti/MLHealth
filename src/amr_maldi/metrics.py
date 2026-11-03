"""Shared evaluation metrics. Changing these affects every result: open a dedicated PR."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def sensitivity_at_specificity(
    y_true: np.ndarray, y_score: np.ndarray, specificity: float
) -> float:
    """Best sensitivity achievable with specificity >= `specificity`."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    ok = fpr <= (1.0 - specificity)
    return float(tpr[ok].max()) if ok.any() else 0.0


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width-bin ECE for binary probabilities."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.clip((y_prob * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def evaluate(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Standard metric bundle reported for every model."""
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec90": sensitivity_at_specificity(y_true, y_prob, 0.90),
        "ece": expected_calibration_error(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }
