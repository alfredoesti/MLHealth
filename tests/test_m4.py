"""Tests for M4: bootstrap, temporal development experiment and the guarded final
evaluation. Synthetic data only; no real test data is read."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from amr_maldi.data import N_BINS, REPO_ROOT, pair_dirname
from amr_maldi.evaluation import bootstrap_metrics, summarize_bootstrap
from amr_maldi.final_eval import (
    attach_labels,
    final_external,
    final_temporal,
    load_frozen_test,
)
from amr_maldi.generalisation import (
    degradation,
    development_temporal_frame,
    run_temporal_dev,
    temporal_dev_split,
)
from amr_maldi.tuning import select_and_fit

SPECIES, DRUG = "Escherichia coli", "Ceftriaxone"
TINY = {
    "seed": 0,
    "n_boot": 50,
    "tuning": {"n_iter": 2, "inner_splits": 3},
    "pairs": [{"species": SPECIES, "drug": DRUG}],
    "models": {"logreg": {"fixed": {}, "space": {"C": {"loguniform": [0.1, 1.0]}}}},
}


# ------------------------------------------------------------------ bootstrap


def test_bootstrap_resamples_whole_groups():
    y = np.array([0, 1] * 20)
    p = np.linspace(0, 1, 40)
    g = np.repeat(np.arange(20), 2)
    a = bootstrap_metrics(y, p, g, n_boot=30, seed=1)
    b = bootstrap_metrics(y, p, g, n_boot=30, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert {"auroc", "auprc", "ece", "brier", "sens_at_spec90"} <= set(a.columns)


def test_bootstrap_skips_single_class_resamples():
    y = np.array([0] * 9 + [1])
    out = bootstrap_metrics(y, np.linspace(0, 1, 10), None, n_boot=200, seed=0)
    assert 0 < len(out) < 200


def test_summarize_bootstrap():
    boot = pd.DataFrame({"auroc": np.linspace(0.6, 0.8, 101)})
    s = summarize_bootstrap(boot, {"auroc": 0.7})
    assert s["auroc"] == 0.7 and s["auroc_lo"] == pytest.approx(0.605)
    assert s["auroc_hi"] == pytest.approx(0.795)


# ------------------------------------------------------------- fake project


def _spectrum_file(path: Path, values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["bin_index binned_intensity"] + [f"{i} {v}" for i, v in enumerate(values)]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Fake DRIAMS-A (2015-2018, strat CSVs) + DRIAMS-B (2018, clean CSV) + split dir."""
    root = tmp_path / "DRIAMS"
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(root))
    rng = np.random.default_rng(0)
    rows = []
    for yr, n in ((2015, 20), (2016, 60), (2017, 60), (2018, 40)):
        for i in range(n):
            lab = i % 2
            code = f"a{yr}_{i}"
            spec = rng.random(N_BINS) * 1e-4
            spec[100:400] += 1e-3 * lab
            _spectrum_file(root / "DRIAMS-A" / "binned_6000" / str(yr) / f"{code}.txt", spec)
            rows.append(
                {
                    "code": code,
                    "species": SPECIES,
                    "patient_no": f"{i // 2}_{yr}_{SPECIES}",
                    DRUG: "R" if lab else "S",
                    "year": yr,
                }
            )
    a = pd.DataFrame(rows)
    for yr in (2015, 2016, 2017, 2018):
        d = root / "DRIAMS-A" / "id" / str(yr)
        d.mkdir(parents=True)
        a[a.year == yr].drop(columns="year").to_csv(d / f"{yr}_strat.csv", index=False)
    b_rows = []
    for i in range(30):
        lab = i % 2
        spec = rng.random(N_BINS) * 1e-4
        spec[100:400] += 1e-3 * lab
        _spectrum_file(root / "DRIAMS-B" / "binned_6000" / "2018" / f"b{i}.txt", spec)
        b_rows.append({"species": SPECIES, "code": f"b{i}", DRUG: "R" if lab else "S"})
    d = root / "DRIAMS-B" / "id" / "2018"
    d.mkdir(parents=True)
    pd.DataFrame(b_rows).to_csv(d / "2018_clean.csv", index=False)

    pair_dir = tmp_path / "splits" / pair_dirname(SPECIES, DRUG)
    (pair_dir / "external").mkdir(parents=True)
    a["group"] = a["patient_no"]
    a["label"] = (a[DRUG] == "R").astype(float)
    cols = ["code", "group", "year", "label"]
    dev = a[a.year < 2018]
    held_out_a = dev.groupby("year").head(4)  # pretend these are A holdout_test rows
    dev[~dev.code.isin(held_out_a.code)][cols].to_csv(pair_dir / "holdout_train.csv", index=False)
    dev[cols].to_csv(pair_dir / "temporal_train.csv", index=False)
    a[a.year == 2018][["code", "group", "year"]].to_csv(pair_dir / "temporal_test.csv", index=False)
    pd.DataFrame({"code": [f"b{i}" for i in range(30)], "site": "B", "year": 2018}).to_csv(
        pair_dir / "external" / "B_test.csv", index=False
    )
    meta = {"sites": {"B": {"low_power": True}, "D": {"available": False}}}
    (pair_dir / "external" / "metadata.json").write_text(json.dumps(meta))
    return tmp_path, pair_dir, set(held_out_a.code)


# ---------------------------------------------------------- temporal dev


def test_select_and_fit_only_uses_train_idx():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    n = 120
    y = np.tile([0, 1], n // 2)
    X = np.column_stack([rng.normal(size=(n, 3)) + y[:, None], np.arange(n)])  # last = row id
    groups = np.repeat(np.arange(n // 2), 2).astype(str)
    train_idx = np.arange(80)
    seen: list[set] = []

    class Spy:
        def __init__(self, params):
            self.m = LogisticRegression(**params)

        def fit(self, Xf, yf):
            seen.append(set(Xf[:, -1].astype(int)))
            self.m.fit(Xf[:, :-1], yf)
            return self

        def predict_proba(self, Xp):
            return self.m.predict_proba(Xp[:, :-1])

    space = {"C": {"loguniform": [0.01, 1.0]}}
    _, params, score = select_and_fit(Spy, space, X, y, groups, train_idx, 3, 0, 3)
    assert len(seen) == 4 and all(s <= set(train_idx) for s in seen)
    assert seen[-1] == set(train_idx) and "C" in params and 0 <= score <= 1


def test_development_frame_excludes_a_test_codes(project):
    _, pair_dir, held_out = project
    df = development_temporal_frame(pair_dir)
    assert not set(df["code"]) & held_out and len(df) > 0


def test_temporal_dev_split_disjoint_patients():
    rng = np.random.default_rng(0)
    years = np.repeat([2015, 2016, 2017], 40)
    y = rng.integers(0, 2, 120)
    groups = np.array([f"{i // 2}_{yr}" for i, yr in enumerate(years)])
    train, in_time, out_time = temporal_dev_split(years, y, groups, [2015, 2016], 2017)
    assert set(years[train]) <= {2015, 2016} and set(years[out_time]) == {2017}
    assert not set(groups[train]) & set(groups[in_time])
    assert len(set(train) | set(in_time)) == 80


def test_temporal_dev_split_with_cross_year_patients():
    """Regression: with patient bases as groups, a patient seen in 2016 and 2017 made
    temporal_dev_split raise; it must be dropped from the training pool instead."""
    years = np.repeat([2015, 2016, 2017], 40)
    y = np.tile([0, 1], 60)
    groups = np.array([str(i % 50) for i in range(120)])  # bases repeat across years
    train, in_time, out_time = temporal_dev_split(years, y, groups, [2015, 2016], 2017)
    assert not set(groups[train]) & (set(groups[in_time]) | set(groups[out_time]))
    assert set(years[out_time]) == {2017} and len(out_time) == 40
    assert len(train) > 0 and len(in_time) > 0


def test_degradation_delta_is_out_minus_in():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 50)
    prob = np.clip(y * 0.6 + rng.random(100) * 0.5, 0, 1)
    groups = np.arange(100).astype(str)
    rows = degradation(y, prob, groups, np.arange(50), np.arange(50, 100), 50, 0)
    assert [r["eval_set"] for r in rows] == ["in_time", "out_of_time", "delta_out_minus_in"]
    assert rows[2]["auroc"] == pytest.approx(rows[1]["auroc"] - rows[0]["auroc"])
    assert rows[0]["n"] == 50 and rows[2]["n"] is None and rows[2]["n_boot_pairs"] <= 50


def test_run_temporal_dev_never_reads_test(project, monkeypatch):
    tmp, _, _ = project
    real = pd.read_csv

    def guarded(path, *a, **k):
        assert "test" not in Path(str(path)).name, path
        return real(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", guarded)
    cfg = {
        **TINY,
        "name": "dev",
        "temporal": {"train_years": [2015, 2016], "val_year": 2017, "n_boot": 30},
    }
    out = run_temporal_dev(cfg, tmp / "splits", tmp / "results", cache_dir=None)
    assert set(out["eval_set"]) == {"in_time", "out_of_time", "delta_out_minus_in"}
    monkeypatch.setattr(pd, "read_csv", real)
    preds = pd.read_csv(tmp / "results" / "dev" / "temporal_dev_predictions.csv")
    assert set(preds["eval_set"]) == {"in_time", "out_of_time"}
    assert preds["y_prob"].between(0, 1).all()
    n = out.set_index("eval_set").loc[["in_time", "out_of_time"], "n"]
    assert len(preds) == int(n.sum())
    assert set(preds.loc[preds.eval_set == "out_of_time", "year"]) == {2017}


# --------------------------------------------------------- final evaluation


def test_final_eval_requires_confirmation(project):
    tmp, pair_dir, _ = project
    with pytest.raises(PermissionError):
        load_frozen_test(pair_dir / "temporal_test.csv")
    with pytest.raises(PermissionError):
        attach_labels(pd.DataFrame({"code": []}), "B", SPECIES, DRUG)
    with pytest.raises(PermissionError):
        final_temporal(TINY, splits_dir=tmp / "splits", cache_dir=None)
    with pytest.raises(PermissionError):
        final_external(TINY, splits_dir=tmp / "splits", cache_dir=None)


def test_attach_labels_external_and_a(project):
    _, pair_dir, _ = project
    b = load_frozen_test(pair_dir / "external" / "B_test.csv", confirm=True)
    lab = attach_labels(b, "B", SPECIES, DRUG, confirm=True)
    assert lab["label"].tolist()[:4] == [0.0, 1.0, 0.0, 1.0]
    a = load_frozen_test(pair_dir / "temporal_test.csv", confirm=True)
    assert attach_labels(a, "A", SPECIES, DRUG, confirm=True)["label"].notna().all()


def test_attach_labels_missing_label_raises(project):
    with pytest.raises(ValueError, match="no valid label"):
        attach_labels(
            pd.DataFrame({"code": ["zzz"], "year": [2018]}), "B", SPECIES, DRUG, confirm=True
        )


def test_final_runs_on_synthetic_data(project):
    tmp, _, _ = project
    t = final_temporal(TINY, confirm=True, splits_dir=tmp / "splits", cache_dir=None)
    assert t.loc[0, "eval_set"] == "A_temporal_2018" and t.loc[0, "auroc"] > 0.9
    e = final_external(TINY, confirm=True, splits_dir=tmp / "splits", cache_dir=None)
    assert list(e["eval_set"]) == ["external_B"] and bool(e.loc[0, "low_power"])


def test_final_returns_and_writes_predictions(project):
    from amr_maldi.final_eval import write_results

    tmp, _, _ = project
    t, tp = final_temporal(
        TINY, confirm=True, splits_dir=tmp / "splits", cache_dir=None, return_predictions=True
    )
    assert len(tp) == t.loc[0, "n"] and set(tp["year"]) == {2018}
    assert {"code", "group", "y_true", "y_prob"} <= set(tp.columns)
    e, ep = final_external(
        TINY, confirm=True, splits_dir=tmp / "splits", cache_dir=None, return_predictions=True
    )
    assert len(ep) == e.loc[0, "n"] and set(ep["eval_set"]) == {"external_B"}
    out = write_results(t, {**TINY, "name": "fin"}, "temporal", tmp / "results", predictions=tp)
    assert len(pd.read_csv(out / "final_temporal_predictions.csv")) == len(tp)


def test_final_script_refuses_without_flag():
    r = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "final_evaluation.py"),
            "--config",
            "x",
            "--mode",
            "temporal",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "confirm-final-evaluation" in r.stderr


def test_m4_configs_match_tuned_configs():
    def load(name):
        return yaml.safe_load((REPO_ROOT / "configs" / name).read_text(encoding="utf-8"))

    models = {**load("baseline_tuned.yaml")["models"], **load("m3_tuned.yaml")["models"]}
    for name in ("m4_temporal_dev.yaml", "m4_final.yaml"):
        cfg = load(name)
        assert cfg["models"] == models, name
        assert cfg["tuning"] == load("baseline_tuned.yaml")["tuning"], name
