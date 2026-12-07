"""Tests for the M2 evaluation pipeline (synthetic data only, no DRIAMS needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_maldi.data import (
    N_BINS,
    binned_spectrum_path,
    load_binned_spectra,
    load_cv_folds,
    load_partition,
    pair_dirname,
    read_binned_spectrum,
)
from amr_maldi.evaluation import cross_validate, summarize
from amr_maldi.models import MODELS, build_model, model_factory
from amr_maldi.run import fold_indices, load_config, main, run_experiment

SPECIES, DRUG = "Escherichia coli", "Ceftriaxone"


def _write_spectrum(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["bin_index binned_intensity"] + [f"{i} {v}" for i, v in enumerate(values)]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    """Fake DRIAMS tree + split dir with 2 CV folds and a (decoy) test file."""
    data_root = tmp_path / "DRIAMS"
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(data_root))
    rng = np.random.default_rng(0)
    n = 40
    codes = [f"code{i:03d}" for i in range(n)]
    years = np.where(np.arange(n) < 20, 2016, 2017)
    labels = np.tile([0, 1], n // 2)
    for c, yr, lab in zip(codes, years, labels, strict=True):
        spec = rng.random(N_BINS) * 1e-4
        spec[100] += 1e-3 * lab  # learnable signal
        _write_spectrum(data_root / "DRIAMS-A" / "binned_6000" / str(yr) / f"{c}.txt", spec)

    pair_dir = tmp_path / "splits" / pair_dirname(SPECIES, DRUG)
    pair_dir.mkdir(parents=True)
    train = pd.DataFrame(
        {"code": codes, "group": [f"p{i // 2}" for i in range(n)], "year": years, "label": labels}
    )
    train.to_csv(pair_dir / "holdout_train.csv", index=False)
    (pair_dir / "metadata.json").write_text(json.dumps({"sha256": {"holdout_train.csv": "h"}}))
    pd.DataFrame({"code": ["x"], "group": ["q"], "year": [2018]}).to_csv(
        pair_dir / "holdout_test.csv", index=False
    )
    halves = [train.iloc[:20], train.iloc[20:]]
    for i in range(2):
        halves[1 - i].to_csv(pair_dir / f"cv_fold{i}_train.csv", index=False)
        halves[i].to_csv(pair_dir / f"cv_fold{i}_val.csv", index=False)
    return tmp_path, pair_dir


def test_pair_dirname():
    assert pair_dirname("Staphylococcus aureus", "Oxacillin") == "Staphylococcus_aureus_Oxacillin"


@pytest.mark.parametrize("name", ["holdout_test", "temporal_test"])
def test_load_partition_refuses_test(fake_project, name):
    _, pair_dir = fake_project
    with pytest.raises(PermissionError):
        load_partition(pair_dir, name)


def test_load_partition_requires_complete_labels(tmp_path):
    pd.DataFrame({"code": ["a"], "label": [np.nan]}).to_csv(tmp_path / "x_train.csv", index=False)
    with pytest.raises(ValueError):
        load_partition(tmp_path, "x_train")


def test_load_cv_folds(fake_project):
    _, pair_dir = fake_project
    folds = load_cv_folds(pair_dir)
    assert len(folds) == 2
    assert set(folds[0][0]["code"]).isdisjoint(folds[0][1]["code"])


def test_load_cv_folds_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cv_folds(tmp_path)


def test_binned_spectrum_path(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    p = binned_spectrum_path("abc_MALDI1", 2018)
    assert p == tmp_path / "DRIAMS-A" / "binned_6000" / "2018" / "abc_MALDI1.txt"


def test_read_binned_spectrum_checks_length(tmp_path):
    _write_spectrum(tmp_path / "s.txt", np.ones(10))
    with pytest.raises(ValueError, match="expected 6000 bins"):
        read_binned_spectrum(tmp_path / "s.txt")


def test_load_binned_spectra_order_and_cache(fake_project):
    tmp, _ = fake_project
    cache = tmp / "cache"
    X = load_binned_spectra(["code001", "code000"], [2016, 2016], cache_dir=cache)
    assert X.shape == (2, N_BINS) and X.dtype == np.float32
    direct = read_binned_spectrum(binned_spectrum_path("code000", 2016))
    np.testing.assert_array_equal(X[1], direct)
    assert len(list(cache.glob("*.npy"))) == 1
    X2 = load_binned_spectra(["code001", "code000"], [2016, 2016], cache_dir=cache)
    np.testing.assert_array_equal(X, X2)


def test_load_binned_spectra_length_mismatch():
    with pytest.raises(ValueError):
        load_binned_spectra(["a"], [2016, 2017], cache_dir=None)


@pytest.mark.parametrize("name", ["logreg", "lightgbm", "mlp"])
def test_build_model_fits(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] > 0).astype(int)
    params = {"max_iter": 300} if name == "mlp" else {}
    if name == "lightgbm":
        params = {"n_estimators": 10, "min_child_samples": 5}
    model = build_model(name, params, seed=1).fit(X, y)
    prob = model.predict_proba(X)[:, 1]
    assert prob.shape == (60,) and np.all((prob >= 0) & (prob <= 1))


def test_build_model_unknown():
    with pytest.raises(ValueError, match="Unknown model"):
        model_factory("svm")


def test_logreg_scaler_fit_on_train_only():
    """The scaler lives inside the pipeline, so it only sees the training fold."""
    X_train = np.arange(20, dtype=float).reshape(10, 2)
    y_train = np.tile([0, 1], 5)
    model = build_model("logreg").fit(X_train, y_train)
    np.testing.assert_allclose(model[0].mean_, X_train.mean(axis=0))


def test_cross_validate_and_summarize():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] + 0.3 * rng.normal(size=80) > 0).astype(int)
    idx = np.arange(80)
    folds = [(idx[idx % 2 == 0], idx[idx % 2 == 1]), (idx[idx % 2 == 1], idx[idx % 2 == 0])]
    per_fold = cross_validate(model_factory("logreg"), X, y, folds)
    assert list(per_fold["fold"]) == [0, 1]
    per_fold2, preds = cross_validate(model_factory("logreg"), X, y, folds, return_predictions=True)
    pd.testing.assert_frame_equal(per_fold, per_fold2)
    assert sorted(preds["row"]) == list(range(80))  # every spectrum predicted once
    assert preds["y_prob"].between(0, 1).all()
    np.testing.assert_array_equal(preds["y_true"], y[preds["row"]])
    assert {"auroc", "auprc", "sens_at_spec90", "ece", "brier"} <= set(per_fold.columns)
    summ = summarize(per_fold)
    assert summ.loc[0, "auroc_mean"] == pytest.approx(per_fold["auroc"].mean())
    assert summ.loc[0, "auroc_std"] == pytest.approx(per_fold["auroc"].std(ddof=1))
    assert "fold_mean" not in summ.columns and "n_val_mean" not in summ.columns


def test_cross_validate_rejects_overlapping_fold():
    X = np.zeros((4, 1))
    y = np.array([0, 1, 0, 1])
    with pytest.raises(ValueError, match="overlap"):
        cross_validate(model_factory("logreg"), X, y, [(np.array([0, 1, 2]), np.array([2, 3]))])


def test_summarize_grouped():
    df = pd.DataFrame({"model": ["a", "a", "b", "b"], "fold": [0, 1, 0, 1], "auroc": [1, 3, 2, 2]})
    out = summarize(df, group_cols=["model"]).set_index("model")
    assert out.loc["a", "auroc_mean"] == 2 and out.loc["b", "auroc_std"] == 0


def test_fold_indices_maps_codes():
    codes = pd.Series(["a", "b", "c", "d"])
    folds = [(pd.DataFrame({"code": ["a", "b"]}), pd.DataFrame({"code": ["d"]}))]
    ((tr, va),) = fold_indices(codes, folds)
    assert list(tr) == [0, 1] and list(va) == [3]


def test_fold_indices_unknown_code():
    folds = [(pd.DataFrame({"code": ["zz"]}), pd.DataFrame({"code": ["a"]}))]
    with pytest.raises(ValueError, match="not in holdout_train"):
        fold_indices(pd.Series(["a"]), folds)


def test_load_config_validates(tmp_path):
    (tmp_path / "bad.yaml").write_text("name: x\nseed: 1\n")
    with pytest.raises(ValueError, match="missing keys"):
        load_config(tmp_path / "bad.yaml")


def test_repo_baseline_config_is_valid():
    from amr_maldi.data import REPO_ROOT

    cfg = load_config(REPO_ROOT / "configs" / "baseline_cv.yaml")
    assert set(cfg["models"]) <= set(MODELS)
    for pair in cfg["pairs"]:
        assert (
            REPO_ROOT / "data" / "splits" / pair_dirname(pair["species"], pair["drug"])
        ).is_dir()


def test_run_experiment_end_to_end(fake_project, monkeypatch):
    tmp, pair_dir = fake_project

    def _no_test(path, *a, **k):  # the runner must never open a test partition
        assert "test" not in Path(path).name, path
        return real_read_csv(path, *a, **k)

    real_read_csv = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", _no_test)
    cfg = {
        "name": "toy",
        "seed": 0,
        "site": "A",
        "pairs": [{"species": SPECIES, "drug": DRUG}],
        "models": {"logreg": {"C": 1.0}},
    }
    summary = run_experiment(cfg, tmp / "splits", tmp / "results", cache_dir=None)
    assert len(summary) == 1 and summary.loc[0, "model"] == "logreg"
    out = tmp / "results" / "toy"
    per_fold = pd.read_csv(out / "cv_per_fold.csv")
    assert len(per_fold) == 2
    preds = pd.read_csv(out / "cv_predictions.csv")
    train = pd.read_csv(pair_dir / "holdout_train.csv")
    assert {"species", "drug", "model", "code", "group", "year", "fold", "y_true", "y_prob"} <= set(
        preds.columns
    )
    assert sorted(preds["code"]) == sorted(train["code"])  # one out-of-fold row per spectrum
    merged = preds.merge(train, on="code")
    assert (merged["y_true"] == merged["label"].astype(int)).all()
    info = json.loads((out / "run_info.json").read_text())
    assert info["config"]["seed"] == 0
    assert info["split_hashes"][pair_dir.name] == {"holdout_train.csv": "h"}


def test_main_requires_config():
    with pytest.raises(SystemExit):
        main([])


def test_split_hashes_excludes_test(tmp_path):
    from amr_maldi.run import split_hashes

    meta = {"sha256": {"holdout_train.csv": "a", "holdout_test.csv": "b", "temporal_test.csv": "c"}}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    assert split_hashes(tmp_path) == {"holdout_train.csv": "a"}


def test_package_versions_keys():
    from amr_maldi.run import package_versions

    assert {"numpy", "pandas", "scikit-learn", "lightgbm"} <= set(package_versions())
