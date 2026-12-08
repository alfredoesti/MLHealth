"""Tests for the paired fold-by-fold comparison (Task 1)."""

from __future__ import annotations

import pandas as pd
import pytest

from amr_maldi.ablation import paired_fold_differences, summarize_differences


def _run(offset=0.0, n_val=100, folds=(0, 1, 2)):
    return pd.DataFrame(
        {
            "species": "S",
            "drug": "D",
            "model": "lr",
            "fold": list(folds),
            "n_val": n_val,
            "auroc": [0.80 + offset, 0.82 + offset, 0.78 + offset],
            "auprc": [0.6, 0.6, 0.6],
            "sens_at_spec90": [0.5, 0.5, 0.5],
            "ece": [0.10 - offset, 0.10, 0.10 + offset],
            "brier": [0.1, 0.1, 0.1],
        }
    )


def test_paired_differences_and_summary():
    d = paired_fold_differences(_run(), _run(offset=0.02))
    assert d["auroc_diff"].round(10).tolist() == [0.02, 0.02, 0.02]
    s = summarize_differences(d).iloc[0]
    assert s["auroc_diff_mean"] == pytest.approx(0.02)
    assert s["auroc_folds_b_better"] == 3
    # ECE: lower is better; b is lower in fold 0, equal in 1, higher in 2
    assert s["ece_folds_b_better"] == 1
    assert s["n_folds"] == 3


def test_paired_differences_rejects_different_folds():
    with pytest.raises(ValueError, match="different folds"):
        paired_fold_differences(_run(), _run(folds=(0, 1, 3)))
    with pytest.raises(ValueError, match="fold sizes"):
        paired_fold_differences(_run(), _run(n_val=99))
    with pytest.raises(ValueError, match="duplicated"):
        paired_fold_differences(pd.concat([_run(), _run()]), _run())


def test_repo_ablation_configs_match_their_references():
    """Tuned arm = baseline_tuned except name; untuned arm = same pairs/seed, no tuning."""
    from amr_maldi.data import REPO_ROOT
    from amr_maldi.run import load_config

    tuned = load_config(REPO_ROOT / "configs" / "m2_ablation_tuned.yaml")
    base = load_config(REPO_ROOT / "configs" / "baseline_tuned.yaml")
    untuned = load_config(REPO_ROOT / "configs" / "m2_ablation_untuned.yaml")
    assert {**tuned, "name": "x"} == {**base, "name": "x"}
    assert untuned["pairs"] == base["pairs"] and untuned["seed"] == base["seed"]
    assert set(untuned["models"]) == set(base["models"])
    assert "tuning" not in untuned
    assert not any("space" in spec for spec in untuned["models"].values())
