"""Tests for subset evaluation of out-of-fold predictions (Task 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr_maldi.subset_eval import subset_fold_metrics, workstations


def _preds():
    y = np.array([0, 1, 0, 1, 1, 1])
    p = np.array([0.1, 0.9, 0.4, 0.6, 0.95, 0.97])
    return pd.DataFrame(
        {"species": "S", "drug": "D", "model": "m", "fold": 0, "y_true": y, "y_prob": p}
    )


def test_subset_fold_metrics_all_vs_subset():
    preds = _preds()
    keep = np.array([True, True, True, True, False, False])
    out = pd.concat(
        [
            subset_fold_metrics(preds, np.ones(6, bool), "all"),
            subset_fold_metrics(preds, keep, "subset"),
        ]
    ).set_index("subset")
    assert out.loc["all", "n"] == 6 and out.loc["subset", "n"] == 4
    assert out.loc["subset", "n_resistant"] == 2
    assert out.loc["subset", "auroc"] == pytest.approx(1.0)


def test_subset_fold_metrics_single_class_is_nan_and_length_checked():
    preds = _preds()
    out = subset_fold_metrics(preds, preds["y_true"].to_numpy() == 1, "only_r")
    assert np.isnan(out.loc[0, "auroc"])
    with pytest.raises(ValueError):
        subset_fold_metrics(preds, np.ones(3, bool), "bad")


def test_workstations_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    d = tmp_path / "DRIAMS-A" / "id" / "2016"
    d.mkdir(parents=True)
    pd.DataFrame({"code": ["a", "b"], "workstation": ["Blood", "HospitalHygiene"]}).to_csv(
        d / "2016_strat.csv", index=False
    )
    ws = workstations(pd.Series(["b", "a"], index=[5, 6]), pd.Series([2016, 2016]))
    assert ws.tolist() == ["HospitalHygiene", "Blood"] and ws.index.tolist() == [5, 6]
    with pytest.raises(ValueError):
        workstations(pd.Series(["zz"]), pd.Series([2016]))
