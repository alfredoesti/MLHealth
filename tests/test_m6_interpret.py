"""Tests for the M6 interpretability analyses. Synthetic data only."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import yaml

from amr_maldi.data import REPO_ROOT
from amr_maldi.interpret import (
    bin_to_mz,
    explanation_stability,
    importance_rank,
    l1_logreg_params,
    lightgbm_shap,
    lr_coefficients,
    mz_to_bin,
    peak_report,
    permute_labels_by_group,
    shift_robustness,
    shift_spectra,
    shortcut_auroc,
    top_bins,
    topk_overlap,
)
from amr_maldi.models import build_model


def _peaks(n=300, d=200, seed=0):
    """Resistance = a peak at bin 50; everything else noise."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    X = rng.gamma(1.0, 0.1, (n, d))
    X[:, 50] += 2.0 * y
    groups = np.arange(n).astype(str)
    return X, y, groups


def test_mz_grid():
    assert mz_to_bin(2415) == 138
    assert bin_to_mz(138) == pytest.approx(2415.5)


def test_l1_logreg_is_sparse_and_finds_peak():
    X, y, _ = _peaks()
    m = build_model("logreg", l1_logreg_params(0.05), 0)
    m.fit(X, y)
    coef = lr_coefficients(m)
    assert top_bins(coef, 1)[0] == 50 and (coef == 0).mean() > 0.5


def test_lightgbm_shap_shape_and_peak():
    X, y, _ = _peaks()
    m = build_model("lightgbm", {"n_estimators": 30}, 0)
    m.fit(X, y)
    shap = lightgbm_shap(m, X[:20])
    assert shap.shape == (20, X.shape[1])
    assert top_bins(np.abs(shap).mean(0), 1)[0] == 50


def test_topk_overlap_and_rank():
    a = np.zeros(100)
    a[[10, 20, 30]] = [3, 2, 1]
    b = np.zeros(100)
    b[[11, 20, 70]] = [3, 2, 1]
    assert topk_overlap(a, b, 3) == pytest.approx(1 / 3)
    assert topk_overlap(a, b, 3, tolerance=1) == pytest.approx(2 / 3)
    assert importance_rank(a, [30, 31]) == 3 and importance_rank(-a, [10]) == 1


def test_permute_labels_by_group_keeps_patients_consistent():
    y = np.array([1, 1, 0, 0, 0, 1, 1])
    g = np.array(["a", "a", "b", "b", "c", "d", "d"])
    p = permute_labels_by_group(y, g, seed=3)
    for grp in np.unique(g):
        assert len(set(p[g == grp])) == 1
    assert sorted(p[[0, 2, 4, 5]]) == sorted([1, 0, 0, 1])


def test_peak_report():
    X, y, _ = _peaks(d=300)
    X[:, 138] = X[:, 50]
    r = peak_report(X, y, mz=2415, tolerance=1)
    assert r["auroc_univariate"] > 0.95 and r["bins"] == "137,138,139"
    assert r["mean_intensity_R"] > r["mean_intensity_S"]


def test_shift_spectra():
    X = np.arange(10, dtype=float)[None, :]
    np.testing.assert_array_equal(shift_spectra(X, 2)[0], [0, 0, 0, 1, 2, 3, 4, 5, 6, 7])
    np.testing.assert_array_equal(shift_spectra(X, -1)[0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 0])
    np.testing.assert_array_equal(shift_spectra(X, 0), X)


def test_shift_robustness_single_bin_model_breaks():
    X, y, _ = _peaks()
    m = build_model("lightgbm", {"n_estimators": 30}, 0)
    m.fit(X, y)
    r = shift_robustness(m, X, y, [0, 3]).set_index("shift_bins")
    assert r.loc[0, "auroc"] > 0.95 and r.loc[3, "auroc"] < 0.7
    assert r.loc[3, "shift_da"] == 9
    e = explanation_stability(m, X[:30], [0, 3]).set_index("shift_bins")
    assert e.loc[0, "cosine_aligned"] == pytest.approx(1.0)
    assert e.loc[3, "cosine_aligned"] < 0.5


def test_shortcut_auroc_detects_batch_and_not_noise():
    rng = np.random.default_rng(0)
    n = 240
    year = np.repeat([2015, 2016, 2017], n // 3)
    X = rng.normal(size=(n, 20))
    groups = np.arange(n).astype(str)
    lgb = {"n_estimators": 30}
    noise = shortcut_auroc(X, year, groups, "lightgbm", lgb, 3, 0)
    X[:, 0] += (year - 2015) * 4.0
    batch = shortcut_auroc(X, year, groups, "lightgbm", lgb, 3, 0)
    assert noise["auroc"] < 0.65 < 0.9 < batch["auroc"] and batch["n_classes"] == 3
    site = shortcut_auroc(X, np.where(year == 2015, "A", "B"), groups, "logreg", {}, 3, 0)
    assert site["n_classes"] == 2 and site["auroc"] > 0.9
    with pytest.raises(ValueError):
        shortcut_auroc(X, np.zeros(n), groups)


def test_run_interpret_on_synthetic_project(tmp_path, monkeypatch):
    from amr_maldi.interpret_run import run_interpret, site_shortcut

    spec = importlib.util.spec_from_file_location(
        "smoke", REPO_ROOT / "scripts" / "smoke_synthetic.py"
    )
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    monkeypatch.setenv("MLSALUD_DATA_DIR", "unset")
    _, splits = smoke.build_synthetic_project(tmp_path, n_patients=25)
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "m6_interpret.yaml").read_text())
    cfg["pairs"] = [{"species": "Staphylococcus aureus", "drug": "Oxacillin"}]
    cfg["models"] = {"logreg": {"C": 0.01, "max_iter": 500}}
    cfg["importance"]["lightgbm"] = {"n_estimators": 20}
    cfg["importance"]["shap_max_samples"] = 30
    cfg["shifts"] = [0, 2]
    cfg["shortcut"]["probes"] = {"lightgbm": {"n_estimators": 20}}
    cfg["shortcut"]["n_splits"] = 3
    t = run_interpret(cfg, splits, tmp_path / "results", None)
    out = tmp_path / "results" / "m6_interpret"
    for name in ("importance", "stability", "sanity", "peak", "shift", "shortcut"):
        assert (out / f"{name}.csv").exists()
    assert (out / "figures" / "importance_Staphylococcus_aureus_Oxacillin.png").exists()
    # the synthetic S. aureus resistance peak sits at m/z ~2415
    assert t["peak"]["auroc_univariate"].iloc[0] > 0.9
    s = t["sanity"].groupby("permuted_labels")["val_auroc"].mean()
    assert s[False] > s[True]
    with pytest.raises(PermissionError):
        site_shortcut(cfg)


def test_explained_lightgbm_uses_per_pair_models_entry_by_default():
    from amr_maldi.interpret_run import pair_config

    pair = {"species": "Staphylococcus aureus", "drug": "Oxacillin"}
    models = {"lightgbm": {"by_pair": {"Staphylococcus aureus|Oxacillin": {"num_leaves": 7}}}}
    cfg = {"importance": {"top_k": 5}, "models": models}
    assert pair_config(cfg, pair)["importance"]["lightgbm"] == {"num_leaves": 7}
    cfg["importance"]["lightgbm"] = {"num_leaves": 3}
    assert pair_config(cfg, pair)["importance"]["lightgbm"] == {"num_leaves": 3}
