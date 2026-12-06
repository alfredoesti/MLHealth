"""Tests for the reduced-compute budget and the synthetic smoke data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr_maldi.budget import apply_budget, subsample_train, train_fraction
from amr_maldi.data import N_BINS, read_binned_spectrum
from amr_maldi.synthetic import (
    RESISTANCE_PEAKS,
    bin_to_mz,
    make_synthetic_driams,
    mz_to_bin,
    synthetic_spectrum,
)

CFG = {
    "seed": 0,
    "tuning": {"n_iter": 8},
    "models": {
        "logreg": {"fixed": {"max_iter": 2000}, "space": {"C": {"loguniform": [0.1, 1]}}},
        "mlp": {"fixed": {"max_iter": 200}, "space": {"alpha": {"loguniform": [0.1, 1]}}},
        "cnn1d": {"fixed": {"max_epochs": 30}, "space": {"lr": {"loguniform": [0.1, 1]}}},
    },
}


def test_no_budget_is_identity():
    assert apply_budget(CFG) == CFG and train_fraction(CFG) == 1.0


def test_budget_caps_every_epoch_model_and_tuning():
    out = apply_budget({**CFG, "budget": {"max_epochs": 10, "n_iter": 3}})
    assert out["models"]["cnn1d"]["fixed"]["max_epochs"] == 10
    assert out["models"]["mlp"]["fixed"]["max_iter"] == 10
    assert out["models"]["logreg"]["fixed"]["max_iter"] == 2000  # not epoch-based
    assert out["tuning"]["n_iter"] == 3
    assert CFG["models"]["cnn1d"]["fixed"]["max_epochs"] == 30  # input not mutated


def test_budget_caps_plain_cv_specs_and_never_raises_a_cap():
    cfg = {"models": {"mlp": None, "cnn1d": {"max_epochs": 5}}, "budget": {"max_epochs": 10}}
    out = apply_budget(cfg)
    assert out["models"]["mlp"] == {"max_iter": 10}
    assert out["models"]["cnn1d"]["max_epochs"] == 5


@pytest.mark.parametrize("budget", [{"bogus": 1}, {"train_fraction": 0}, {"train_fraction": 2}])
def test_budget_validation(budget):
    with pytest.raises(ValueError):
        apply_budget({**CFG, "budget": budget})


def test_subsample_train_keeps_whole_patients():
    groups = np.repeat(np.arange(50), 3).astype(str)
    idx = np.arange(0, 120)
    sub = subsample_train(idx, groups, 0.5, seed=1)
    assert set(sub) <= set(idx)
    kept = set(groups[sub])
    assert len(kept) == 20  # half of the 40 patients in idx
    assert all(set(np.flatnonzero(groups == g)) <= set(sub) for g in kept)
    np.testing.assert_array_equal(sub, subsample_train(idx, groups, 0.5, seed=1))
    np.testing.assert_array_equal(subsample_train(idx, groups, 1.0, 0), idx)


def test_mz_bin_grid():
    assert mz_to_bin(2415) == 138 and bin_to_mz(138) == pytest.approx(2414.0)
    assert mz_to_bin(2000) == 0 and mz_to_bin(19999) == N_BINS - 1


def test_synthetic_spectrum_has_resistance_peaks():
    rng = np.random.default_rng(0)
    sa = "Staphylococcus aureus"
    r = np.mean([synthetic_spectrum(rng, sa, True, 2016) for _ in range(20)], 0)
    s = np.mean([synthetic_spectrum(rng, sa, False, 2016) for _ in range(20)], 0)
    for b in RESISTANCE_PEAKS["Staphylococcus aureus"]:
        assert r[b] > s[b] + 3e-4
    shifted = synthetic_spectrum(np.random.default_rng(1), "Escherichia coli", False, 2018, 2)
    assert shifted.shape == (N_BINS,) and (shifted >= 0).all()


def test_make_synthetic_driams_layout(tmp_path):
    root = make_synthetic_driams(tmp_path, n_patients=5, years=(2015, 2016), n_external=3)
    strat = pd.read_csv(root / "DRIAMS-A" / "id" / "2016" / "2016_strat.csv")
    assert {"code", "species", "patient_no", "Oxacillin", "Ceftriaxone"} <= set(strat.columns)
    code = strat["code"].iloc[0]
    x = read_binned_spectrum(root / "DRIAMS-A" / "binned_6000" / "2016" / f"{code}.txt")
    assert x.shape == (N_BINS,)
    clean = pd.read_csv(root / "DRIAMS-B" / "id" / "2018" / "2018_clean.csv")
    assert len(clean) == 9 and "patient_no" not in clean.columns
    # some 2015 patients come back in 2016 (cross-year patients exist)
    s15 = pd.read_csv(root / "DRIAMS-A" / "id" / "2015" / "2015_strat.csv")
    base = lambda df: set(df["patient_no"].str.split("_").str[0] + df["species"])  # noqa: E731
    assert base(s15) & base(strat)


def test_reduced_mode_end_to_end_on_synthetic_project(tmp_path, monkeypatch):
    """train_fraction shrinks every training fold; validation folds stay the same."""
    import importlib.util

    from amr_maldi.data import REPO_ROOT
    from amr_maldi.run import run_experiment

    spec = importlib.util.spec_from_file_location(
        "smoke", REPO_ROOT / "scripts" / "smoke_synthetic.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    monkeypatch.setenv("MLSALUD_DATA_DIR", "unset")
    _, splits = smoke.build_synthetic_project(tmp_path, n_patients=12)
    cfg = {
        "name": "t",
        "seed": 0,
        "site": "A",
        "pairs": [{"species": "Escherichia coli", "drug": "Ceftriaxone"}],
        "models": {"logreg": {"max_iter": 500}},
    }
    run_experiment(cfg, splits, tmp_path / "full", None)
    run_experiment({**cfg, "budget": {"train_fraction": 0.5}}, splits, tmp_path / "half", None)
    full = pd.read_csv(tmp_path / "full" / "t" / "cv_per_fold.csv")
    half = pd.read_csv(tmp_path / "half" / "t" / "cv_per_fold.csv")
    assert (half["n_train"] < 0.7 * full["n_train"]).all()
    assert (half["n_val"] == full["n_val"]).all()
