"""Shared evaluation loop: fit per fold, score validation, aggregate mean +- std.

Metric definitions live in `amr_maldi.metrics` (frozen); this module only
orchestrates them so that every method is evaluated the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from amr_maldi.metrics import evaluate


def cross_validate(
    make_model: Callable[[], object],
    X: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Fit a fresh model on each fold's train indices and evaluate on its val indices.

    Any preprocessing must be part of the model (e.g. an sklearn Pipeline) so that
    it is fitted on the training fold only. Returns one row of metrics per fold.
    """
    rows = []
    for i, (tr, va) in enumerate(folds):
        if np.intersect1d(tr, va).size:
            raise ValueError(f"Fold {i}: train and validation indices overlap")
        model = make_model()
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[va])[:, 1]
        rows.append({"fold": i, "n_train": len(tr), "n_val": len(va), **evaluate(y[va], prob)})
    return pd.DataFrame(rows)


def summarize(per_fold: pd.DataFrame, group_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Mean and sample std (ddof=1) of every metric column, optionally per group."""
    skip = {"fold", "n_train", "n_val", *group_cols}
    metric_cols = [
        c for c in per_fold.columns if c not in skip and pd.api.types.is_numeric_dtype(per_fold[c])
    ]
    if not group_cols:
        row = {}
        for m in metric_cols:
            row[f"{m}_mean"] = per_fold[m].mean()
            row[f"{m}_std"] = per_fold[m].std(ddof=1)
        return pd.DataFrame([row])
    out = per_fold.groupby(list(group_cols))[metric_cols].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()
