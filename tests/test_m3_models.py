"""Tests for the M3 models (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest

from amr_maldi.models import build_model
from amr_maldi.models.cnn import CNN1DClassifier
from amr_maldi.models.pike import HeatSmoother, build_pike_gp


def _spectra(n=80, bins=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, bins)).astype(np.float32) * 0.1
    y = np.tile([0, 1], n // 2)
    X[y == 1, 60] += 1.0  # resistant spectra carry a peak
    return X, y


def test_cnn_fits_and_predicts_probabilities():
    X, y = _spectra()
    m = CNN1DClassifier(channels=4, kernel_size=5, max_epochs=5, batch_size=16).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (80, 2) and np.allclose(p.sum(axis=1), 1)
    assert np.all((p >= 0) & (p <= 1))


def test_cnn_is_reproducible_with_seed():
    X, y = _spectra()
    kw = {"channels": 4, "kernel_size": 5, "max_epochs": 3, "batch_size": 16, "random_state": 1}
    p1 = CNN1DClassifier(**kw).fit(X, y).predict_proba(X)
    p2 = CNN1DClassifier(**kw).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_cnn_standardisation_uses_training_rows_only():
    X, y = _spectra()
    m = CNN1DClassifier(channels=4, kernel_size=5, max_epochs=1, random_state=0).fit(X, y)
    # stats come exactly from the fit rows minus the internal early-stopping rows
    idx = np.random.default_rng(0).permutation(len(y))
    tr = idx[max(1, len(y) // 10) :]
    np.testing.assert_allclose(m.mean_, X[tr].mean(axis=0).astype(np.float32), rtol=1e-5)
    # and predicting on shifted data never refits them
    before = m.mean_.copy()
    m.predict_proba(X + 100.0)
    np.testing.assert_array_equal(m.mean_, before)


def test_cnn_learns_a_peak_shaped_signal():
    """Resistant spectra carry a Gaussian peak (several bins wide), as in real MALDI data."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    n, bins = 200, 120
    y = np.tile([0, 1], n // 2)
    peak = np.exp(-((np.arange(bins) - 60) ** 2) / (2 * 3.0**2)).astype(np.float32)
    X = rng.random((n, bins)).astype(np.float32) * 0.1
    X_new = rng.random((n, bins)).astype(np.float32) * 0.1
    X[y == 1] += peak
    X_new[y == 1] += peak
    m = CNN1DClassifier(channels=4, kernel_size=5, max_epochs=15, batch_size=16).fit(X, y)
    assert roc_auc_score(y, m.predict_proba(X_new)[:, 1]) > 0.9


def test_heat_smoother_matches_pike_kernel():
    """<Hx, Hy> for unit spikes i, j decays like exp(-(i-j)^2 / (8t)) (PIKE)."""
    t, n = 3.0, 200
    H = HeatSmoother(t)
    e = np.eye(n)
    base = H.transform(e[[100]]) @ H.transform(e[[100]]).T
    for d in (1, 3, 6):
        k = H.transform(e[[100]]) @ H.transform(e[[100 + d]]).T
        assert k[0, 0] / base[0, 0] == pytest.approx(np.exp(-(d**2) / (8 * t)), rel=0.02)


def test_pike_gp_fits_and_separates():
    X, y = _spectra()
    m = build_pike_gp(t=2.0, amplitude=100.0).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert p[y == 1].mean() > p[y == 0].mean()


@pytest.mark.parametrize("name", ["cnn1d", "pike_gp"])
def test_build_model_registry(name):
    params = {"channels": 4, "kernel_size": 5, "max_epochs": 1} if name == "cnn1d" else {"t": 1.0}
    X, y = _spectra(n=40)
    p = build_model(name, params, seed=0).fit(X, y).predict_proba(X)
    assert p.shape == (40, 2)


def test_repo_m3_config_same_budget_as_baselines():
    from amr_maldi.data import REPO_ROOT
    from amr_maldi.run import load_config

    m3 = load_config(REPO_ROOT / "configs" / "m3_tuned.yaml")
    base = load_config(REPO_ROOT / "configs" / "baseline_tuned.yaml")
    assert m3["tuning"] == base["tuning"]
    assert m3["seed"] == base["seed"] and m3["pairs"] == base["pairs"]
