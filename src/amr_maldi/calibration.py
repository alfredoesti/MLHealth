"""RQ-d (M5): reliability diagrams and post-hoc recalibration of P(resistant).

Recalibrators map a model's probability p to a calibrated probability. They are
always fitted on predictions for patients that are NOT the ones they are evaluated
on (`crossfit_calibrate`, or fit on a validation set and apply to another set):
fitting a calibrator on the evaluation set would be leakage.

Methods (all monotone, so ranking metrics such as AUROC barely change):
  - none:        identity (reference);
  - platt:       logistic regression on logit(p) (slope + intercept);
  - temperature: logit(p) / T with a single T (Guo et al. 2017), no intercept;
  - isotonic:    non-parametric monotone fit (needs more data, can overfit).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import beta
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

CALIBRATION_METHODS = ("none", "platt", "temperature", "isotonic")
EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return expit(np.asarray(z, dtype=float))


class IdentityCalibrator:
    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, dtype=float)


class PlattCalibrator:
    """sigmoid(a * logit(p) + b), a and b by (essentially unpenalised) max likelihood."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], y)
        return self

    def transform(self, p):
        return self.lr_.predict_proba(logit(p)[:, None])[:, 1]


class TemperatureCalibrator:
    """sigmoid(logit(p) / T); T > 1 softens over-confident predictions."""

    def fit(self, p, y):
        z, y = logit(p), np.asarray(y, dtype=float)

        def nll(log_t):
            q = np.clip(sigmoid(z / np.exp(log_t)), EPS, 1 - EPS)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

        self.temperature_ = float(np.exp(minimize_scalar(nll, bounds=(-5, 5), method="bounded").x))
        return self

    def transform(self, p):
        return sigmoid(logit(p) / self.temperature_)


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.iso_.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def transform(self, p):
        return self.iso_.predict(np.asarray(p, dtype=float))


def make_calibrator(method: str):
    """Unfitted calibrator for one of CALIBRATION_METHODS."""
    classes = {
        "none": IdentityCalibrator,
        "platt": PlattCalibrator,
        "temperature": TemperatureCalibrator,
        "isotonic": IsotonicCalibrator,
    }
    if method not in classes:
        raise ValueError(f"Unknown calibration method '{method}'. Use {CALIBRATION_METHODS}")
    return classes[method]()


def fit_apply(method: str, y_fit, p_fit, p_apply) -> np.ndarray:
    """Fit a calibrator on (p_fit, y_fit) and return calibrated p_apply."""
    y_fit = np.asarray(y_fit)
    if method != "none" and len(np.unique(y_fit)) < 2:
        raise ValueError("Calibration set has a single class")
    return make_calibrator(method).fit(np.asarray(p_fit), y_fit).transform(np.asarray(p_apply))


def crossfit_calibrate(
    y: np.ndarray,
    p: np.ndarray,
    groups: np.ndarray,
    method: str,
    n_splits: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Calibrated probabilities where each patient's value comes from a calibrator
    fitted on the OTHER patients (stratified, patient-grouped `n_splits`-fold)."""
    y, p, groups = np.asarray(y), np.asarray(p, dtype=float), np.asarray(groups)
    if method == "none":
        return p.copy()
    out = np.full(len(p), np.nan)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, app_idx in sgkf.split(np.zeros(len(y)), y, groups):
        out[app_idx] = fit_apply(method, y[fit_idx], p[fit_idx], p[app_idx])
    return out


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width bins (same as metrics.expected_calibration_error): count, mean
    predicted probability, observed fraction resistant and its 95% Clopper-Pearson CI."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        n = int(m.sum())
        if n == 0:
            continue
        k = int(y[m].sum())
        lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
        hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        rows.append(
            {
                "bin": b,
                "n": n,
                "mean_pred": float(p[m].mean()),
                "frac_pos": k / n,
                "frac_pos_lo": float(lo),
                "frac_pos_hi": float(hi),
            }
        )
    return pd.DataFrame(rows)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Cox calibration: fit y ~ a + b * logit(p). Perfect calibration: b = 1, a = 0.
    b < 1 means over-confident (too extreme) predictions."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p)[:, None], np.asarray(y))
    return {"cal_slope": float(lr.coef_[0, 0]), "cal_intercept": float(lr.intercept_[0])}
