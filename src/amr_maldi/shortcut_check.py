"""Temporal-shortcut check (M4/M6): does the year signal in the spectra inflate results?

M6 found that spectra predict the acquisition year (AUROC 0.94-0.98) and resistance
prevalence falls by year, so a model could score resistance partly through "year". Three
checks on saved development predictions (no test data):

1. ``within_year_auroc``: AUROC pooled over years vs the n-weighted mean of per-year
   AUROCs. A year shortcut inflates the pooled value (it separates years with different
   prevalence) but cannot help inside one year.
2. ``year_prior_auroc``: AUROC of a score that only knows the year (the year's prevalence
   on the other CV folds): how much a pure year shortcut could achieve.
3. ``prevalence_matched_auprc``: AUPRC depends on prevalence. For the temporal comparison
   (in-time vs out-of-time), the in-time AUPRC is recomputed after subsampling to the
   out-of-time prevalence, so a drop is not just the lower prevalence of the later year.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

KEYS = ["species", "drug", "model"]


def _both(y) -> bool:
    return len(np.unique(y)) == 2


def within_year_auroc(df: pd.DataFrame, keys=KEYS, min_n: int = 30) -> pd.DataFrame:
    """Pooled vs within-year AUROC per group (years with both classes and >= min_n rows)."""
    rows = []
    for key, g in df.groupby(keys, sort=True):
        per_year = [
            (yr, len(gy), roc_auc_score(gy["y_true"], gy["y_prob"]))
            for yr, gy in g.groupby("year")
            if len(gy) >= min_n and _both(gy["y_true"])
        ]
        if not per_year or not _both(g["y_true"]):
            continue
        n = np.array([p[1] for p in per_year], dtype=float)
        a = np.array([p[2] for p in per_year])
        pooled = roc_auc_score(g["y_true"], g["y_prob"])
        within = float(np.average(a, weights=n))
        rows.append(
            {
                **dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True)),
                "n": len(g),
                "years": ",".join(str(p[0]) for p in per_year),
                "pooled_auroc": pooled,
                "within_year_auroc": within,
                "pooled_minus_within": pooled - within,
                "min_year_auroc": float(a.min()),
                "max_year_auroc": float(a.max()),
            }
        )
    return pd.DataFrame(rows)


def year_prior_auroc(df: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """AUROC of the out-of-fold year prevalence as the only score (needs a `fold` column)."""
    rows = []
    for key, g in df.groupby(keys, sort=True):
        g = g.reset_index(drop=True)
        prior = np.full(len(g), np.nan)
        for f in g["fold"].unique():
            other = g[g["fold"] != f]
            prev = other.groupby("year")["y_true"].mean()
            idx = (g["fold"] == f).to_numpy()
            fallback = other["y_true"].mean()
            prior[idx] = g.loc[idx, "year"].map(prev).fillna(fallback).to_numpy()
        rows.append(
            {
                **dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True)),
                "year_prior_auroc": roc_auc_score(g["y_true"], prior),
            }
        )
    return pd.DataFrame(rows)


def prevalence_matched_auprc(
    y: np.ndarray, p: np.ndarray, target_prev: float, n_rep: int = 200, seed: int = 0
) -> tuple[float, float]:
    """Mean and std AUPRC after subsampling (without replacement) to `target_prev`.

    Only one class is subsampled: positives if the prevalence is above the target,
    negatives otherwise, keeping as many spectra as possible.
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if not 0 < target_prev < 1 or len(pos) == 0 or len(neg) == 0:
        raise ValueError("target prevalence must be in (0, 1) and both classes present")
    if len(pos) / len(y) > target_prev:
        n_pos, n_neg = int(round(target_prev * len(neg) / (1 - target_prev))), len(neg)
    else:
        n_pos, n_neg = len(pos), int(round(len(pos) * (1 - target_prev) / target_prev))
    n_pos, n_neg = max(1, min(n_pos, len(pos))), max(1, min(n_neg, len(neg)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rep):
        idx = np.concatenate(
            [rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
        )
        vals.append(average_precision_score(y[idx], p[idx]))
    return float(np.mean(vals)), float(np.std(vals))


def temporal_prevalence_table(
    pred: pd.DataFrame, n_rep: int = 200, seed: int = 0, keys=KEYS
) -> pd.DataFrame:
    """In-time vs out-of-time AUPRC with the in-time set matched to out-of-time prevalence.

    `pred` has an `eval_set` column with values `in_time` and `out_of_time`.
    """
    rows = []
    for key, g in pred.groupby(keys, sort=True):
        it, ot = g[g["eval_set"] == "in_time"], g[g["eval_set"] == "out_of_time"]
        prev_it, prev_ot = it["y_true"].mean(), ot["y_true"].mean()
        m, s = prevalence_matched_auprc(it["y_true"], it["y_prob"], prev_ot, n_rep, seed)
        auprc_ot = average_precision_score(ot["y_true"], ot["y_prob"])
        rows.append(
            {
                **dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True)),
                "prevalence_in_time": prev_it,
                "prevalence_out_of_time": prev_ot,
                "auroc_in_time": roc_auc_score(it["y_true"], it["y_prob"]),
                "auroc_out_of_time": roc_auc_score(ot["y_true"], ot["y_prob"]),
                "auprc_in_time": average_precision_score(it["y_true"], it["y_prob"]),
                "auprc_in_time_matched": m,
                "auprc_in_time_matched_std": s,
                "auprc_out_of_time": auprc_ot,
                "auprc_drop_raw": average_precision_score(it["y_true"], it["y_prob"]) - auprc_ot,
                "auprc_drop_matched": m - auprc_ot,
            }
        )
    return pd.DataFrame(rows)


def dev_vs_final_table(
    dev: pd.DataFrame,
    final: pd.DataFrame,
    n_rep: int = 200,
    seed: int = 42,
    keys=KEYS,
) -> pd.DataFrame:
    """Development vs final AUROC/AUPRC, with the development AUPRC at the final prevalence.

    `dev` holds development predictions (one development set per key); `final` holds the
    final predictions with an `eval_set` column (one row group per final set). Final sets
    with a single class are skipped (no AUROC/AUPRC).
    """
    rows = []
    dev_groups = dict(tuple(dev.groupby(keys, sort=True)))
    for (*key, eval_set), g in final.groupby([*keys, "eval_set"], sort=True):
        d = dev_groups.get(tuple(key))
        if d is None or not _both(g["y_true"]) or not _both(d["y_true"]):
            continue
        prev_final = g["y_true"].mean()
        m, s = prevalence_matched_auprc(d["y_true"], d["y_prob"], prev_final, n_rep, seed)
        auprc_dev = average_precision_score(d["y_true"], d["y_prob"])
        auprc_final = average_precision_score(g["y_true"], g["y_prob"])
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "eval_set": eval_set,
                "n_dev": len(d),
                "n_final": len(g),
                "prevalence_dev": d["y_true"].mean(),
                "prevalence_final": prev_final,
                "auroc_dev": roc_auc_score(d["y_true"], d["y_prob"]),
                "auroc_final": roc_auc_score(g["y_true"], g["y_prob"]),
                "auprc_dev": auprc_dev,
                "auprc_dev_matched": m,
                "auprc_dev_matched_std": s,
                "auprc_final": auprc_final,
                "auprc_drop_raw": auprc_dev - auprc_final,
                "auprc_drop_matched": m - auprc_final,
            }
        )
    return pd.DataFrame(rows)
