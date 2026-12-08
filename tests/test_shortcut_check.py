"""Tests for the temporal-shortcut checks (synthetic predictions)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr_maldi.shortcut_check import (
    dev_vs_final_table,
    prevalence_matched_auprc,
    temporal_prevalence_table,
    within_year_auroc,
    year_prior_auroc,
)


def _frame(year_only: bool, seed: int = 0) -> pd.DataFrame:
    """Two years with different prevalence; the score is either the year or real signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for year, prev in ((2016, 0.4), (2017, 0.1)):
        y = (rng.random(400) < prev).astype(int)
        score = (
            np.full(400, prev) + rng.normal(0, 0.01, 400)
            if year_only
            else y + rng.normal(0, 1, 400)
        )
        rows.append(
            pd.DataFrame(
                {"year": year, "y_true": y, "y_prob": score, "fold": rng.integers(0, 5, 400)}
            )
        )
    df = pd.concat(rows, ignore_index=True)
    return df.assign(species="S", drug="D", model="m")


def test_year_shortcut_inflates_pooled_but_not_within_year_auroc():
    t = within_year_auroc(_frame(year_only=True)).iloc[0]
    assert t["pooled_auroc"] > 0.6
    assert abs(t["within_year_auroc"] - 0.5) < 0.1
    assert t["pooled_minus_within"] > 0.1
    real = within_year_auroc(_frame(year_only=False)).iloc[0]
    assert abs(real["pooled_minus_within"]) < 0.05


def test_year_prior_auroc_detects_prevalence_differences():
    a = year_prior_auroc(_frame(year_only=False)).iloc[0]["year_prior_auroc"]
    assert a > 0.6  # prevalence 0.4 vs 0.1: the year alone ranks above chance


def test_prevalence_matching_reaches_target_and_lowers_auprc():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.4).astype(int)
    p = y + rng.normal(0, 1.2, 2000)
    m, s = prevalence_matched_auprc(y, p, 0.1, n_rep=50, seed=0)
    from sklearn.metrics import average_precision_score

    assert m < average_precision_score(y, p) and s > 0
    with pytest.raises(ValueError):
        prevalence_matched_auprc(y, p, 1.0)


def test_temporal_table_has_raw_and_matched_drops():
    df = _frame(year_only=False)
    df["eval_set"] = np.where(df["year"] == 2016, "in_time", "out_of_time")
    t = temporal_prevalence_table(df, n_rep=20).iloc[0]
    assert t["prevalence_in_time"] > t["prevalence_out_of_time"]
    assert t["auprc_drop_matched"] < t["auprc_drop_raw"]


def test_dev_vs_final_table_matches_prevalence_and_skips_one_class_sets():
    rng = np.random.default_rng(2)

    def preds(n, prev, eval_set=None):
        y = (rng.random(n) < prev).astype(int)
        df = pd.DataFrame({"y_true": y, "y_prob": y + rng.normal(0, 1.0, n)})
        df = df.assign(species="S", drug="D", model="m")
        return df if eval_set is None else df.assign(eval_set=eval_set)

    dev = preds(1500, 0.4)
    one_class = preds(50, 0.0, "external_X")
    final = pd.concat([preds(600, 0.1, "external_B"), one_class], ignore_index=True)
    t = dev_vs_final_table(dev, final, n_rep=20)
    assert list(t["eval_set"]) == ["external_B"]
    row = t.iloc[0]
    assert row["auprc_dev_matched"] < row["auprc_dev"]
    assert abs(row["auprc_drop_matched"]) < abs(row["auprc_drop_raw"])
