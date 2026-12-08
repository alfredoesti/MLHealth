"""Tests for the main-region marking of importance maps (Task 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amr_maldi.importance_regions import main_regions, merge_bins, top_regions


def _imp(n=100):
    rows = []
    for method in ("lr_l1", "lightgbm_shap"):
        for permuted in (False, True):
            v = np.full(n, 0.001)
            if not permuted:
                v[[10, 11, 13]] = [0.10, 0.08, 0.05]  # one region of 3 top bins (gap 2)
                v[60] = 0.20 if method == "lr_l1" else 0.002  # method-specific peak
                if method == "lightgbm_shap":
                    v[80] = 0.15
            rows.append(
                pd.DataFrame(
                    {
                        "species": "S",
                        "drug": "D",
                        "method": method,
                        "permuted_labels": permuted,
                        "bin": np.arange(n),
                        "mz": 2000 + 3.0 * np.arange(n),
                        "importance_mean": v,
                        "importance_std": 0.01,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def test_merge_bins_tolerance():
    assert [r.tolist() for r in merge_bins([13, 10, 11, 40], 2)] == [[10, 11, 13], [40]]
    assert [r.tolist() for r in merge_bins([10, 14], 2)] == [[10], [14]]
    assert merge_bins([], 2) == []


def test_top_regions_ranks_and_describes():
    r = top_regions(_imp(), "lr_l1", k=4, tolerance=2)
    assert r["region_rank"].tolist() == [1, 2]  # top-4 bins 60, 10, 11, 13 -> 2 regions
    first = r.iloc[0]  # 0.10 + 0.08 + 0.05 (+ 0.001 at bin 12) = 0.231 > 0.20
    assert (first["bin_start"], first["bin_end"], first["peak_bin"]) == (10, 13, 10)
    assert first["mz_start"] == 2030.0 and first["mz_end"] == 2042.0
    assert first["ratio_real_vs_permuted"] == pytest.approx(0.231 / 0.004)
    assert r.iloc[1]["peak_bin"] == 60


def test_ratio_is_inf_when_permuted_importance_is_zero():
    imp = _imp()
    perm = (imp["method"] == "lr_l1") & imp["permuted_labels"] & (imp["bin"] == 60)
    imp.loc[perm, "importance_mean"] = 0.0
    r = top_regions(imp, "lr_l1", k=4).set_index("peak_bin")
    assert np.isinf(r.loc[60, "ratio_real_vs_permuted"])


def test_region_auroc():
    from amr_maldi.importance_regions import region_auroc

    X = np.zeros((4, 10))
    X[2:, 3] = 1.0
    assert region_auroc(X, [0, 0, 1, 1], 2, 4) == 1.0
    assert region_auroc(X, [1, 1, 0, 0], 3, 3) == 0.0
    assert np.isnan(region_auroc(X, [1, 1, 1, 1], 3, 3))


def test_main_regions_consensus_flags():
    out = main_regions(_imp(), k=4, tolerance=2)
    lr = out[out["method"] == "lr_l1"].set_index("peak_bin")
    gb = out[out["method"] == "lightgbm_shap"].set_index("peak_bin")
    assert lr.loc[10, "consensus_other_method"] and gb.loc[10, "consensus_other_method"]
    assert not lr.loc[60, "consensus_other_method"]
    assert not gb.loc[80, "consensus_other_method"]


def test_top_regions_rejects_several_pairs():
    imp = pd.concat([_imp(), _imp().assign(species="T")])
    with pytest.raises(ValueError):
        top_regions(imp, "lr_l1")


@pytest.mark.parametrize(
    "hh, clin, expected",
    [
        (0.79, 0.49, "tracks screening (HospitalHygiene)"),
        (0.12, 0.52, "tracks screening (HospitalHygiene)"),
        (0.74, 0.65, "mixed (screening and clinical R/S)"),
        (0.63, 0.62, "R/S signal in clinical spectra"),
        (0.60, 0.38, "R/S signal in clinical spectra"),
        (0.62, 0.52, "unclear"),
    ],
)
def test_region_reading_thresholds(hh, clin, expected):
    from amr_maldi.importance_regions import region_reading

    assert region_reading(hh, clin) == expected
