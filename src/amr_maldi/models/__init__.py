"""Baseline model factory (Weis et al. 2022 style baselines on binned spectra)."""

from __future__ import annotations

from collections.abc import Callable

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ("logreg", "lightgbm", "mlp", "cnn1d", "pike_gp")


def build_model(name: str, params: dict | None = None, seed: int = 0):
    """Return an unfitted estimator. Scaling is inside the pipeline (fit on train only)."""
    params = dict(params or {})
    if name == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(**{"max_iter": 1000, "random_state": seed, **params}),
        )
    if name == "lightgbm":
        return LGBMClassifier(**{"random_state": seed, "verbose": -1, **params})
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPClassifier(**{"random_state": seed, **params}))
    if name == "cnn1d":
        from amr_maldi.models.cnn import CNN1DClassifier

        return CNN1DClassifier(**{"random_state": seed, **params})
    if name == "pike_gp":
        from amr_maldi.models.pike import build_pike_gp

        return build_pike_gp(**{"random_state": seed, **params})
    raise ValueError(f"Unknown model '{name}'. Available: {MODELS}")


def model_factory(name: str, params: dict | None = None, seed: int = 0) -> Callable[[], object]:
    """Zero-argument callable that builds a fresh model (one per fold)."""
    build_model(name, params, seed)  # fail fast on bad names/params
    return lambda: build_model(name, params, seed)


__all__ = ["MODELS", "build_model", "model_factory"]
