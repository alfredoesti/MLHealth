"""Tests for the Weis-protocol evaluation (Task 6). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_maldi.data import N_BINS, REPO_ROOT, pair_dirname
from amr_maldi.weis_protocol import (
    build_weis_model,
    expand_grid,
    outer_splits,
    run_weis_protocol,
    select_params,
)

SPECIES, DRUG = "Escherichia coli", "Ceftriaxone"


def _toy(n=120, bins=30, seed=0):
    rng = np.random.default_rng(seed)
    y = np.tile([0, 1, 0], n // 3)
    X = rng.random((n, bins))
    X[:, 3] += 1.5 * y
    groups = np.array([f"p{i // 2}" for i in range(n)])  # two spectra per patient
    return X, y, groups


def test_outer_splits_grouped_sized_and_seeded():
    X, y, groups = _toy()
    splits = outer_splits(groups, y, n_splits=4, test_size=0.2, seed=7)
    assert len(splits) == 4
    for tr, te in splits:
        assert not set(groups[tr]) & set(groups[te])
        assert len(tr) + len(te) == len(y)
        assert 0.1 < len(te) / len(y) < 0.3
    assert not np.array_equal(splits[0][1], splits[1][1])  # different seeds, different splits
    again = outer_splits(groups, y, n_splits=4, test_size=0.2, seed=7)
    for (a, b), (c, d) in zip(splits, again, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_expand_grid_product_and_list():
    assert expand_grid({"a": [1, 2], "b": ["x"]}) == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]
    assert len(expand_grid([{"a": [1, 2], "b": [3, 4]}, {"a": [0]}])) == 5


@pytest.mark.parametrize(
    "params, l1_ratio, C, n_steps",
    [
        ({"scaler": "standard", "C": 0.1, "penalty": "l1"}, 1.0, 0.1, 2),
        ({"scaler": "none", "C": 10.0, "penalty": "l2"}, 0.0, 10.0, 1),
        ({"scaler": "none", "penalty": "none"}, 0.0, np.inf, 1),
    ],
)
def test_build_weis_logreg_maps_penalty(params, l1_ratio, C, n_steps):
    m = build_weis_model("logreg", params, {"solver": "saga", "class_weight": "balanced"})
    lr = m.steps[-1][1]
    assert len(m.steps) == n_steps
    assert lr.l1_ratio == l1_ratio and lr.C == C and lr.class_weight == "balanced"


def test_build_weis_logreg_l1_solver_only_for_l1():
    fixed = {"solver": "lbfgs", "l1_solver": "liblinear"}
    l1 = build_weis_model("logreg", {"penalty": "l1", "C": 1.0}, fixed).steps[-1][1]
    l2 = build_weis_model("logreg", {"penalty": "l2", "C": 1.0}, fixed).steps[-1][1]
    assert l1.solver == "liblinear" and l2.solver == "lbfgs"
    assert fixed == {"solver": "lbfgs", "l1_solver": "liblinear"}  # caller's dict untouched
    X, y, _ = _toy()
    assert (
        build_weis_model("logreg", {"penalty": "l1", "C": 1.0}, fixed).fit(X, y).score(X, y) > 0.8
    )


def test_build_weis_model_rejects_unknown():
    with pytest.raises(ValueError):
        build_weis_model("mlp", {})
    with pytest.raises(ValueError):
        build_weis_model("logreg", {"penalty": "elasticnet"})


def test_select_params_uses_train_only_and_skips_failing_configs(monkeypatch):
    X, y, groups = _toy()
    tr, te = outer_splits(groups, y, n_splits=1, seed=0)[0]
    seen = []
    import amr_maldi.weis_protocol as wp

    real = wp._score_one

    def spy(name, params, fixed, seed, X_, y_, a, b, metric):
        seen.append(np.concatenate([a, b]))
        return real(name, params, fixed, seed, X_, y_, a, b, metric)

    monkeypatch.setattr(wp, "_score_one", spy)
    grid = [
        {"boosting_type": ["gbdt"], "n_estimators": [20], "learning_rate": [0.1]},
        {"boosting_type": ["rf"], "n_estimators": [20]},  # LightGBM rf without bagging fails
    ]
    best, score, table = select_params("lightgbm", grid, {"n_jobs": 1}, X, y, groups, tr, seed=0)
    assert best["boosting_type"] == "gbdt" and score > 0.7
    assert table["n_failed_folds"].tolist() == [0, 5]
    assert np.isnan(table.iloc[1, 1])
    used = np.unique(np.concatenate(seen))
    assert not set(used) & set(te)  # the outer test part is never used for selection


def test_run_weis_protocol_end_to_end(tmp_path, monkeypatch):
    data_root = tmp_path / "DRIAMS"
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(data_root))
    rng = np.random.default_rng(1)
    n = 60
    codes = [f"c{i:03d}" for i in range(n)]
    labels = np.tile([0, 1, 0], n // 3)
    for c, lab in zip(codes, labels, strict=True):
        spec = rng.random(N_BINS) * 1e-4
        spec[50] += 1e-3 * lab
        p = data_root / "DRIAMS-A" / "binned_6000" / "2016" / f"{c}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = ["bin_index binned_intensity"] + [f"{i} {v}" for i, v in enumerate(spec)]
        p.write_text("\n".join(lines) + "\n")
    pair_dir = tmp_path / "splits" / pair_dirname(SPECIES, DRUG)
    pair_dir.mkdir(parents=True)
    pd.DataFrame(
        {"code": codes, "group": [f"p{i // 2}" for i in range(n)], "year": 2016, "label": labels}
    ).to_csv(pair_dir / "holdout_train.csv", index=False)
    (pair_dir / "metadata.json").write_text(json.dumps({"sha256": {"holdout_train.csv": "h"}}))
    pd.DataFrame({"code": ["x"], "group": ["q"], "year": [2018]}).to_csv(
        pair_dir / "holdout_test.csv", index=False
    )
    real_read_csv = pd.read_csv

    def _no_test(path, *a, **k):  # the runner must never open a test partition
        assert "test" not in Path(path).name, path
        return real_read_csv(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", _no_test)
    cfg = {
        "name": "toy_weis",
        "seed": 0,
        "site": "A",
        "protocol": {"n_splits": 2, "test_size": 0.2, "inner_splits": 3, "metric": "auroc"},
        "pairs": [{"species": SPECIES, "drug": DRUG}],
        "models": {
            "logreg": {
                "fixed": {"solver": "saga", "max_iter": 200, "class_weight": "balanced"},
                "grid": {"scaler": ["standard"], "C": [0.1, 1.0], "penalty": ["l2"]},
            },
            "lightgbm": {
                "fixed": {"class_weight": "balanced", "n_jobs": 1},
                "grid": {"n_estimators": [10], "learning_rate": [0.1]},
            },
        },
    }
    summary = run_weis_protocol(cfg, tmp_path / "splits", tmp_path / "results", cache_dir=None)
    assert set(summary["model"]) == {"logreg", "lightgbm"}
    out = tmp_path / "results" / "toy_weis"
    per_split = real_read_csv(out / "per_split.csv")
    assert len(per_split) == 4 and per_split["split"].tolist() == [0, 1, 0, 1]
    assert {"auroc", "auprc", "sens_at_spec90", "ece", "brier", "best_params"} <= set(
        per_split.columns
    )
    for f in ("summary.csv", "grid_scores.csv", "predictions.csv", "run_info.json"):
        assert (out / f).exists()


def test_filter_workstations_drops_listed_and_rejects_unknown(tmp_path, monkeypatch):
    from amr_maldi.weis_protocol import filter_workstations

    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    for year, rows in {
        2016: [("a", "Blood"), ("b", "HospitalHygiene")],
        2017: [("c", "Urine")],
    }.items():
        d = tmp_path / "DRIAMS-A" / "id" / str(year)
        d.mkdir(parents=True)
        pd.DataFrame(rows, columns=["code", "workstation"]).to_csv(
            d / f"{year}_strat.csv", index=False
        )
    frame = pd.DataFrame({"code": ["a", "b", "c"], "year": [2016, 2016, 2017], "label": [0, 1, 0]})
    kept, dropped = filter_workstations(frame, ["HospitalHygiene"])
    assert kept["code"].tolist() == ["a", "c"] and dropped == {"HospitalHygiene": 1}
    same, none = filter_workstations(frame, None)
    assert len(same) == 3 and none == {}
    with pytest.raises(ValueError, match="no workstation"):
        filter_workstations(frame.assign(code=["a", "b", "zz"]), ["HospitalHygiene"])


def test_repo_weis_protocol_config_matches_authors_grid():
    """The committed config keeps the authors' LightGBM/LR search dimensions."""
    from amr_maldi.run import load_config

    cfg = load_config(REPO_ROOT / "configs" / "weis_protocol.yaml")
    assert cfg["protocol"]["n_splits"] == 10 and cfg["protocol"]["test_size"] == 0.2
    assert set(cfg["models"]) == {"logreg", "lightgbm"}
    lr_fixed = cfg["models"]["logreg"]["fixed"]
    assert lr_fixed["class_weight"] == "balanced"
    assert len(expand_grid(cfg["models"]["logreg"]["grid"])) == 30  # authors' full LR grid
    assert cfg["models"]["lightgbm"]["fixed"]["class_weight"] == "balanced"
