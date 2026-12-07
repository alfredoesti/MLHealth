"""Tests for M5 (RQ-d): recalibration, reliability tables, abstention and the runner.
Synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr_maldi.calibration import (
    CALIBRATION_METHODS,
    calibration_slope_intercept,
    crossfit_calibrate,
    fit_apply,
    make_calibrator,
    reliability_table,
)
from amr_maldi.metrics import expected_calibration_error
from amr_maldi.selective import (
    apply_abstention,
    aurc,
    fit_abstention_thresholds,
    risk_coverage_curve,
)
from amr_maldi.trust import run_trust


def _overconfident(n=2000, seed=0):
    """True probability q; the 'model' reports a sharpened version of it."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < q).astype(int)
    z = np.log(q / (1 - q)) * 3.0
    return y, 1 / (1 + np.exp(-z)), q


@pytest.mark.parametrize("method", ["platt", "temperature", "isotonic"])
def test_recalibration_reduces_ece_out_of_sample(method):
    y, p, _ = _overconfident()
    raw = expected_calibration_error(y[1000:], p[1000:])
    cal = expected_calibration_error(y[1000:], fit_apply(method, y[:1000], p[:1000], p[1000:]))
    assert cal < raw / 2


def test_temperature_recovers_sharpening_factor():
    y, p, _ = _overconfident(n=20000)
    t = make_calibrator("temperature").fit(p, y).temperature_
    assert t == pytest.approx(3.0, rel=0.15)


def test_identity_and_unknown():
    p = np.array([0.1, 0.9])
    np.testing.assert_array_equal(fit_apply("none", [0, 1], p, p), p)
    with pytest.raises(ValueError):
        make_calibrator("magic")
    with pytest.raises(ValueError, match="single class"):
        fit_apply("platt", [1, 1, 1], [0.2, 0.5, 0.9], p)
    assert set(CALIBRATION_METHODS) == {"none", "platt", "temperature", "isotonic"}


def test_crossfit_never_uses_own_patient():
    """A calibrator fitted on other patients cannot memorise a patient's label."""
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    p = np.full(n, 0.5) + rng.normal(0, 1e-3, n)  # uninformative scores
    groups = np.repeat(np.arange(n // 2), 2).astype(str)
    q = crossfit_calibrate(y, p, groups, "isotonic", n_splits=2, seed=0)
    assert not np.isnan(q).any()
    # in-sample isotonic would separate the labels perfectly on unique scores
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, q) < 0.65
    np.testing.assert_array_equal(crossfit_calibrate(y, p, groups, "none"), p)


def test_reliability_table_matches_ece():
    y, p, _ = _overconfident(n=500)
    t = reliability_table(y, p, 10)
    ece = float((t["n"] / t["n"].sum() * (t["frac_pos"] - t["mean_pred"]).abs()).sum())
    assert ece == pytest.approx(expected_calibration_error(y, p, 10))
    assert ((t["frac_pos_lo"] <= t["frac_pos"]) & (t["frac_pos"] <= t["frac_pos_hi"])).all()


def test_calibration_slope_detects_overconfidence():
    y, p, q = _overconfident(n=5000)
    assert calibration_slope_intercept(y, p)["cal_slope"] == pytest.approx(1 / 3, abs=0.08)
    assert calibration_slope_intercept(y, q)["cal_slope"] == pytest.approx(1.0, abs=0.15)


def test_risk_coverage_curve():
    y = np.array([0, 0, 1, 1, 0, 1])
    p = np.array([0.01, 0.1, 0.99, 0.8, 0.6, 0.45])  # the two least confident are wrong
    c = risk_coverage_curve(y, p)
    assert c["coverage"].iloc[-1] == 1 and c["risk"].iloc[3] == 0
    assert c["risk"].iloc[-1] == pytest.approx(2 / 6)
    assert aurc(c) == pytest.approx(c["risk"].mean())


def test_abstention_thresholds_respect_limits_in_sample():
    y, p, _ = _overconfident(n=3000, seed=2)
    t_lo, t_hi = fit_abstention_thresholds(y, p, 0.05, 0.10, min_calls=10)
    assert t_lo < t_hi
    r = apply_abstention(y, p, t_lo, t_hi)
    assert r["false_susceptible_rate"] <= 0.05 and r["false_resistant_rate"] <= 0.10
    assert 0 < r["coverage"] < 1
    assert r["n_called_S"] + r["n_called_R"] == round(r["coverage"] * len(y))


def test_abstention_never_calls_without_enough_support():
    y = np.array([1, 0] * 10)
    p = np.linspace(0, 1, 20)
    t_lo, t_hi = fit_abstention_thresholds(y, p, 0.0, 0.0, min_calls=5)
    assert t_lo == -np.inf and t_hi == np.inf
    r = apply_abstention(y, p, t_lo, t_hi, groups=np.arange(20))
    assert r["coverage"] == 0 and r["patients_with_early_call"] == 0


def test_abstention_patient_counts():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.5, 1.0, 0.5])
    r = apply_abstention(y, p, 0.1, 0.9, groups=np.array(["a", "a", "b", "c"]))
    assert r["coverage"] == 0.5 and r["n_patients"] == 3
    assert r["patients_with_early_call"] == 2 and r["resistant_flagged_early"] == 0.5


# ------------------------------------------------------------------ runner


def _fake_predictions(tmp_path):
    rng = np.random.default_rng(0)
    rows_cv, rows_t = [], []
    for model in ("logreg", "lightgbm"):
        for fold in range(3):
            y, p, _ = _overconfident(n=200, seed=fold)
            rows_cv.append(
                pd.DataFrame(
                    {
                        "species": "Escherichia coli",
                        "drug": "Ceftriaxone",
                        "model": model,
                        "code": [f"c{fold}_{i}" for i in range(200)],
                        "group": [f"g{fold}_{i // 2}" for i in range(200)],
                        "year": 2016,
                        "fold": fold,
                        "y_true": y,
                        "y_prob": p,
                    }
                )
            )
        for ev in ("in_time", "out_of_time"):
            y, p, _ = _overconfident(n=300, seed=int(rng.integers(100)))
            rows_t.append(
                pd.DataFrame(
                    {
                        "species": "Escherichia coli",
                        "drug": "Ceftriaxone",
                        "model": model,
                        "eval_set": ev,
                        "code": [f"{ev}{i}" for i in range(300)],
                        "group": [f"{ev}{i // 3}" for i in range(300)],
                        "year": 2016 if ev == "in_time" else 2017,
                        "y_true": y,
                        "y_prob": p,
                    }
                )
            )
    cv, t = tmp_path / "cv.csv", tmp_path / "t.csv"
    pd.concat(rows_cv).to_csv(cv, index=False)
    pd.concat(rows_t).to_csv(t, index=False)
    return cv, t


CFG = {
    "name": "m5",
    "seed": 0,
    "n_boot": 30,
    "calibration": {"methods": ["none", "platt", "isotonic"], "n_bins": 10},
    "abstention": {
        "min_calls": 10,
        "policies": [{"max_false_susceptible": 0.05, "max_false_resistant": 0.1}],
    },
}


def test_run_trust_end_to_end(tmp_path):
    cv, t = _fake_predictions(tmp_path)
    cfg = {
        **CFG,
        "sources": [
            {"name": "cv", "kind": "cv", "path": str(cv)},
            {"name": "temporal", "kind": "temporal", "path": str(t)},
        ],
    }
    tables = run_trust(cfg, tmp_path / "results")
    out = tmp_path / "results" / "m5"
    for f in ("calibration_metrics", "reliability_bins", "abstention", "risk_coverage"):
        assert (out / f"{f}.csv").exists()
    assert any(p.name.startswith("reliability_") for p in (out / "figures").iterdir())
    assert any(p.name.startswith("risk_coverage_") for p in (out / "figures").iterdir())
    m = tables["metrics"]
    tm = m[m["source"] == "temporal"].groupby(["eval_set", "method"])["ece"].mean()
    assert tm[("out_of_time", "platt")] < tm[("out_of_time", "none")]
    assert {"ece_lo", "ece_hi"} <= set(m.columns)
    a = tables["abstention"]
    assert set(a["source"]) == {"cv", "temporal"} and a["coverage"].between(0, 1).all()


def test_run_trust_refuses_test_predictions(tmp_path):
    _, t = _fake_predictions(tmp_path)
    df = pd.read_csv(t)
    df.loc[df["eval_set"] == "out_of_time", "eval_set"] = "A_temporal_2018"
    df.to_csv(t, index=False)
    cfg = {**CFG, "sources": [{"name": "x", "kind": "temporal", "path": str(t)}]}
    with pytest.raises(PermissionError):
        run_trust(cfg, tmp_path / "results")


def test_thresholds_from_full_predictions_applied_unchanged_to_new_data():
    from amr_maldi.selective import apply_thresholds, thresholds_from_predictions

    rng = np.random.default_rng(0)

    def frame(n, eval_set=None):
        y = (rng.random(n) < 0.3).astype(int)
        p = np.clip(0.3 + 0.4 * (y - 0.3) + rng.normal(0, 0.15, n), 0, 1)
        d = pd.DataFrame({"species": "S", "drug": "D", "model": "m", "y_true": y, "y_prob": p})
        return d if eval_set is None else d.assign(eval_set=eval_set)

    pol = [{"max_false_susceptible": 0.05, "max_false_resistant": 0.1}]
    t = thresholds_from_predictions(frame(2000), pol, min_calls=10)
    assert len(t) == 1 and t["t_lo"].iloc[0] < t["t_hi"].iloc[0]
    assert t["dev_false_susceptible_rate"].iloc[0] <= 0.05
    new = pd.concat([frame(500, "external_B"), frame(500, "external_C")])
    out = apply_thresholds(new, t)
    assert set(out["eval_set"]) == {"external_B", "external_C"}
    assert (out["t_lo"] == t["t_lo"].iloc[0]).all()
    assert out["coverage"].between(0, 1).all()


def test_threshold_guards_refuse_wrong_mode_missing_groups_and_2018():
    from amr_maldi.selective import apply_thresholds, check_no_year, check_threshold_source

    t = pd.DataFrame(
        {
            "species": ["S"],
            "drug": ["D"],
            "model": ["m"],
            "max_false_susceptible": [0.05],
            "max_false_resistant": [0.1],
            "t_lo": [0.2],
            "t_hi": [0.8],
            "mode": ["external"],
        }
    )
    check_threshold_source(t, "external")
    with pytest.raises(ValueError):
        check_threshold_source(t, "temporal")
    with pytest.raises(ValueError):
        check_threshold_source(t.drop(columns="mode"), "external")
    preds = pd.DataFrame(
        {"species": "S", "drug": "D", "model": "other", "y_true": [0, 1], "y_prob": [0.1, 0.9]}
    )
    with pytest.raises(KeyError):
        apply_thresholds(preds, t)
    check_no_year(pd.DataFrame({"year": [2015, 2017]}), 2018)
    with pytest.raises(ValueError):
        check_no_year(pd.DataFrame({"year": [2017, 2018]}), 2018)


def test_threshold_coverage_checked_against_config():
    from amr_maldi.selective import check_threshold_coverage

    t = pd.DataFrame({"species": ["S", "S"], "drug": ["D", "D"], "model": ["a", "b"]})
    check_threshold_coverage(t, [{"species": "S", "drug": "D"}], ["a", "b"])
    with pytest.raises(KeyError):
        check_threshold_coverage(t, [{"species": "S", "drug": "D"}], ["a", "c"])
