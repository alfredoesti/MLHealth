"""Tests for the RQ-c adaptation curves. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest

from amr_maldi.adaptation import (
    STRATEGIES,
    adaptation_curve,
    fit_params,
    run_hospital_adaptation,
    split_target,
    summarise_curve,
)


def test_split_target_disjoint_patients_and_nested_pool():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 2).astype(str)
    y = np.repeat(rng.integers(0, 2, 60), 2)
    ev, pool = split_target(y, groups, 0.5, seed=1)
    assert not set(groups[ev]) & set(groups[pool])
    assert len(ev) + len(pool) == len(y)
    # first spectra of the pool already contain both classes (round robin)
    assert len(np.unique(y[pool[:4]])) == 2
    ev2, pool2 = split_target(y, groups, 0.5, seed=1)
    np.testing.assert_array_equal(pool, pool2)


def _shifted_task(seed=0, n=300, d=40, prev_s=0.3, prev_t=0.15, effect=1.5):
    """Source and target differ by a mean shift in the features and by prevalence."""
    rng = np.random.default_rng(seed)
    ys = (rng.random(n) < prev_s).astype(int)
    Xs = np.abs(rng.normal(1, 0.5, (n, d)))
    Xs[:, 0] += effect * ys
    yt = (rng.random(n) < prev_t).astype(int)
    Xt = np.abs(rng.normal(1, 0.5, (n, d)))
    Xt[:, 0] += effect * yt
    Xt[:, 1:5] += 2.0  # site effect
    return Xs, ys, Xt, yt, np.arange(n).astype(str)


def test_adaptation_curve_rows_and_label_free_once():
    Xs, ys, Xt, yt, gt = _shifted_task()
    m, p = adaptation_curve(
        "logreg", {"C": 0.1}, Xs, ys, Xt, yt, gt, [0, 20, 60], n_repeats=2, seed=0
    )
    for s in ("source_only", "align_means"):
        assert (m[m["strategy"] == s]["n_target_labelled"] == 0).all()
        assert len(m[m["strategy"] == s]) == 2  # once per repeat
    assert set(m["strategy"]) == set(STRATEGIES)
    assert set(m.loc[m["strategy"] == "pooled", "n_target_labelled"]) == {20, 60}
    assert m["auroc"].between(0, 1).all() and len(p) == m["n_eval"].sum()
    s = summarise_curve(m)
    assert {"auroc_mean", "auroc_std", "ece_mean"} <= set(s.columns)


def test_recalibration_fixes_prevalence_shift():
    Xs, ys, Xt, yt, gt = _shifted_task(seed=3, n=600, prev_s=0.5, prev_t=0.1, effect=0.8)
    m, _ = adaptation_curve(
        "logreg",
        {"C": 0.1},
        Xs,
        ys,
        Xt,
        yt,
        gt,
        [100],
        ["source_only", "recalibrate"],
        n_repeats=3,
        seed=0,
    )
    brier = m.groupby("strategy")["brier"].mean()
    assert brier["recalibrate"] < brier["source_only"]


def test_unknown_strategy():
    Xs, ys, Xt, yt, gt = _shifted_task()
    with pytest.raises(ValueError):
        adaptation_curve("logreg", {}, Xs, ys, Xt, yt, gt, [10], ["magic"])


def test_hospital_adaptation_is_gated():
    with pytest.raises(PermissionError):
        run_hospital_adaptation({"pairs": []})


def test_fit_params_turns_off_mlp_early_stopping_only_when_split_impossible():
    mlp = {"hidden_layer_sizes": [8], "early_stopping": True}
    small = np.array([0, 1] * 5)  # n=10 -> 1 validation sample < 2 classes
    assert fit_params("mlp", mlp, small)["early_stopping"] is False
    assert fit_params("mlp", mlp, small)["hidden_layer_sizes"] == [8]
    assert fit_params("mlp", mlp, np.array([0] * 30 + [1]))["early_stopping"] is False
    big = np.array([0, 1] * 25)
    assert fit_params("mlp", mlp, big) is mlp
    assert fit_params("logreg", {"C": 1.0}, small) == {"C": 1.0}


def test_mlp_target_only_with_ten_labelled_spectra_does_not_crash():
    # regression: m4_adaptation crashed at target_only/size 10 with
    # "test_size = 1 should be greater or equal to the number of classes = 2"
    Xs, ys, Xt, yt, gt = _shifted_task(n=120, d=10)
    params = {"hidden_layer_sizes": [8], "max_iter": 50, "early_stopping": True}
    m, _ = adaptation_curve(
        "mlp", params, Xs, ys, Xt, yt, gt, [0, 10, 50], ["target_only"], n_repeats=1, seed=0
    )
    assert set(m["n_target_labelled"]) == {10, 50}


def test_config_mode_must_match_cli_mode():
    from amr_maldi.adaptation import check_mode

    check_mode({"name": "x"}, "temporal")
    check_mode({"name": "x", "mode": "hospital"}, "hospital")
    with pytest.raises(ValueError):
        check_mode({"name": "x", "mode": "hospital"}, "temporal")


def test_metrics_flag_fits_without_early_stopping():
    Xs, ys, Xt, yt, gt = _shifted_task(n=120, d=10)
    params = {"hidden_layer_sizes": [8], "max_iter": 50, "early_stopping": True}
    m, _ = adaptation_curve(
        "mlp", params, Xs, ys, Xt, yt, gt, [0, 10, 50], ["target_only", "pooled"], 1, seed=0
    )
    flagged = m[m["early_stopping_off"]]
    pairs = set(zip(flagged["strategy"], flagged["n_target_labelled"], strict=True))
    assert pairs == {("target_only", 10)}
