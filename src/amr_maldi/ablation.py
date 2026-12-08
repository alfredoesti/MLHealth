"""Paired fold-by-fold comparison of two CV runs on the same folds (Task 1 ablation).

Both runs must use the same outer folds (same `fold` ids, same validation spectra), so
the difference per fold isolates the factor that changed (e.g. tuning vs. defaults, or
the machine the run was executed on). Development data only (CV inside holdout_train).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["species", "drug", "model", "fold"]
METRICS = ["auroc", "auprc", "sens_at_spec90", "ece", "brier"]
LOWER_IS_BETTER = {"ece", "brier"}


def paired_fold_differences(
    a: pd.DataFrame, b: pd.DataFrame, metrics: list[str] | None = None
) -> pd.DataFrame:
    """Per-fold `b - a` for every metric, matched on species/drug/model/fold.

    Raises if the two runs do not cover exactly the same (species, drug, model, fold)
    rows or if a fold has a different number of validation spectra (not the same folds).
    """
    metrics = list(metrics or METRICS)
    for name, df in (("a", a), ("b", b)):
        if df.duplicated(KEYS).any():
            raise ValueError(f"run {name} has duplicated {KEYS} rows")
    ka = set(map(tuple, a[KEYS].to_numpy()))
    kb = set(map(tuple, b[KEYS].to_numpy()))
    if ka != kb:
        raise ValueError(f"runs cover different folds: {len(ka ^ kb)} unmatched rows")
    m = a[KEYS + ["n_val"] + metrics].merge(
        b[KEYS + ["n_val"] + metrics], on=KEYS, suffixes=("_a", "_b")
    )
    if not np.array_equal(m["n_val_a"].to_numpy(), m["n_val_b"].to_numpy()):
        raise ValueError("validation fold sizes differ: the runs did not use the same folds")
    out = m[KEYS].copy()
    for k in metrics:
        out[f"{k}_a"] = m[f"{k}_a"]
        out[f"{k}_b"] = m[f"{k}_b"]
        out[f"{k}_diff"] = m[f"{k}_b"] - m[f"{k}_a"]
    return out.sort_values(KEYS, ignore_index=True)


def summarize_differences(diffs: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Mean, std (ddof=1), min, max of the per-fold differences, and how many folds favour b.

    "Favour b" means higher for AUROC/AUPRC/sensitivity and lower for ECE/Brier.
    """
    metrics = list(metrics or METRICS)
    rows = []
    for (sp, dr, mo), d in diffs.groupby(["species", "drug", "model"], sort=True):
        row = {"species": sp, "drug": dr, "model": mo, "n_folds": len(d)}
        for k in metrics:
            x = d[f"{k}_diff"].to_numpy()
            better = (x < 0) if k in LOWER_IS_BETTER else (x > 0)
            row.update(
                {
                    f"{k}_a_mean": d[f"{k}_a"].mean(),
                    f"{k}_b_mean": d[f"{k}_b"].mean(),
                    f"{k}_diff_mean": x.mean(),
                    f"{k}_diff_std": x.std(ddof=1) if len(x) > 1 else 0.0,
                    f"{k}_diff_min": x.min(),
                    f"{k}_diff_max": x.max(),
                    f"{k}_folds_b_better": int(better.sum()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)
