"""Tests for nested equal-effort tuning (synthetic data only)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amr_maldi.models import build_model
from amr_maldi.run import evaluate_model
from amr_maldi.tuning import inner_split, sample_configs, tune_and_cross_validate

SPACE = {
    "C": {"loguniform": [1e-3, 10.0]},
    "a": {"uniform": [0.0, 1.0]},
    "k": {"int": [2, 4]},
    "h": {"choice": [[8], [16, 4]]},
}


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    groups = np.repeat(np.arange(n // 2), 2)  # two spectra per patient
    idx = np.arange(n)
    even = (groups % 2) == 0
    folds = [(idx[even], idx[~even]), (idx[~even], idx[even])]
    return X, y, groups, folds


def test_sample_configs_ranges_and_reproducible():
    a = sample_configs(SPACE, 20, seed=3)
    assert a == sample_configs(SPACE, 20, seed=3)
    assert a != sample_configs(SPACE, 20, seed=4)
    for c in a:
        assert 1e-3 <= c["C"] <= 10 and 0 <= c["a"] <= 1 and c["k"] in (2, 3, 4)
        assert c["h"] in ((8,), (16, 4))


def test_sample_configs_rejects_bad_spec():
    with pytest.raises(ValueError, match="Bad search-space"):
        sample_configs({"C": {"normal": [0, 1]}}, 1, 0)


def test_inner_split_is_grouped_and_stratified():
    _, y, groups, _ = _data()
    tr, va = inner_split(y, groups, n_splits=5, seed=0)
    assert not set(groups[tr]) & set(groups[va])
    assert set(y[va]) == {0, 1}


def test_inner_split_single_class_raises():
    y = np.array([0] * 9 + [1])
    groups = np.arange(10)
    with pytest.raises(ValueError):
        inner_split(y, groups, n_splits=2, seed=0)


def test_tune_never_fits_on_outer_validation():
    """Every fit during selection and refit uses only outer-training rows."""
    X, y, groups, folds = _data()
    X = np.column_stack([X, np.arange(len(y))])  # last column = row id
    seen: list[set] = []

    class Spy:
        def __init__(self, params):
            self.model = build_model("logreg", params)

        def fit(self, Xf, yf):
            seen.append(set(Xf[:, -1].astype(int)))
            self.model.fit(Xf[:, :-1], yf)
            return self

        def predict_proba(self, Xp):
            return self.model.predict_proba(Xp[:, :-1])

    out = tune_and_cross_validate(
        Spy, {"C": {"loguniform": [0.01, 1.0]}}, X, y, groups, folds, n_iter=3, seed=0
    )
    assert len(seen) == 2 * (3 + 1)
    for i, (tr, va) in enumerate(folds):
        for fit_rows in seen[i * 4 : (i + 1) * 4]:
            assert fit_rows <= set(tr) and not fit_rows & set(va)
    assert "C" in json.loads(out.loc[0, "best_params"])
    assert {"auprc", "inner_auprc", "brier"} <= set(out.columns)


def test_evaluate_model_fixed_and_tuned():
    X, y, groups, folds = _data()
    cfg = {"seed": 0, "tuning": {"n_iter": 2, "inner_splits": 4}}
    fixed, fixed_preds = evaluate_model("logreg", {"C": 1.0}, cfg, X, y, groups, folds)
    assert "best_params" not in fixed.columns
    tuned, tuned_preds = evaluate_model(
        "logreg",
        {"fixed": {"max_iter": 500}, "space": {"C": {"loguniform": [0.01, 1.0]}}},
        cfg,
        X,
        y,
        groups,
        folds,
    )
    assert len(tuned) == 2 and "best_params" in tuned.columns
    n_val = sum(len(va) for _, va in folds)
    for preds in (fixed_preds, tuned_preds):
        assert len(preds) == n_val
        assert list(preds.columns) == ["fold", "row", "y_true", "y_prob"]


def test_tune_and_cross_validate_predictions_match_metrics():
    from amr_maldi.metrics import evaluate

    X, y, groups, folds = _data()
    out, preds = tune_and_cross_validate(
        lambda p: build_model("logreg", p),
        {"C": {"loguniform": [0.01, 1.0]}},
        X,
        y,
        groups,
        folds,
        n_iter=2,
        seed=0,
        inner_splits=4,
        return_predictions=True,
    )
    for i, (_, va) in enumerate(folds):
        p = preds[preds["fold"] == i]
        assert list(p["row"]) == list(va)
        assert list(p["y_true"]) == list(y[va])
        assert evaluate(p["y_true"].to_numpy(), p["y_prob"].to_numpy())["auroc"] == pytest.approx(
            out.loc[i, "auroc"]
        )


def test_evaluate_model_space_without_tuning_block():
    X, y, groups, folds = _data()
    with pytest.raises(ValueError, match="no 'tuning'"):
        evaluate_model(
            "logreg", {"space": {"C": {"uniform": [0.1, 1]}}}, {"seed": 0}, X, y, groups, folds
        )


def test_config_params_override_model_defaults():
    m = build_model("logreg", {"max_iter": 7})
    assert m[-1].max_iter == 7


def test_summarize_ignores_text_columns():
    from amr_maldi.evaluation import summarize

    df = pd.DataFrame({"fold": [0, 1], "auroc": [0.6, 0.8], "best_params": ["{}", "{}"]})
    out = summarize(df)
    assert "best_params_mean" not in out.columns and out.loc[0, "auroc_mean"] == pytest.approx(0.7)


def test_repo_tuned_config_valid():
    from amr_maldi.data import REPO_ROOT
    from amr_maldi.run import load_config

    cfg = load_config(REPO_ROOT / "configs" / "baseline_tuned.yaml")
    assert int(cfg["tuning"]["n_iter"]) >= 1 and cfg["tuning"]["metric"] == "auprc"
    for name, m in cfg["models"].items():
        assert set(m) <= {"fixed", "space"}, f"{name}: per-model tuning overrides not allowed"
        assert m.get("space"), f"{name} has no search space: it would not be tuned"
        n_iter = cfg["tuning"]["n_iter"]
        assert len(sample_configs(m["space"], n_iter, 0)) == n_iter
