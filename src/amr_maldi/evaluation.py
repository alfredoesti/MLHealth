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
    *,
    return_predictions: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a fresh model on each fold's train indices and evaluate on its val indices.

    Any preprocessing must be part of the model (e.g. an sklearn Pipeline) so that
    it is fitted on the training fold only. Returns one row of metrics per fold, and
    with `return_predictions=True` also the out-of-fold predictions (see
    `fold_predictions`).
    """
    rows, preds = [], []
    for i, (tr, va) in enumerate(folds):
        if np.intersect1d(tr, va).size:
            raise ValueError(f"Fold {i}: train and validation indices overlap")
        model = make_model()
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[va])[:, 1]
        rows.append({"fold": i, "n_train": len(tr), "n_val": len(va), **evaluate(y[va], prob)})
        preds.append(fold_predictions(i, va, y[va], prob))
    per_fold = pd.DataFrame(rows)
    if return_predictions:
        return per_fold, pd.concat(preds, ignore_index=True)
    return per_fold


def fold_predictions(
    fold: int | str, idx: np.ndarray, y_true: np.ndarray, y_prob: np.ndarray
) -> pd.DataFrame:
    """One row per evaluated spectrum: fold, row position, true label, P(resistant).

    `row` is the position in the matrix the model was evaluated on; callers map it
    back to spectrum code / patient group / year before saving.
    """
    return pd.DataFrame(
        {
            "fold": fold,
            "row": np.asarray(idx, dtype=int),
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    )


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


def bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap distribution of every metric in `metrics.evaluate`.

    If `groups` is given, whole groups (patients) are resampled; otherwise single
    spectra (used for DRIAMS-B/C/D, which have no patient id; may underestimate
    variance). Resamples with a single class are skipped. One row per resample.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    if groups is None:
        units = [np.array([i]) for i in range(len(y_true))]
    else:
        groups = np.asarray(groups)
        units = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(len(units), size=len(units))
        idx = np.concatenate([units[k] for k in pick])
        if len(np.unique(y_true[idx])) < 2:
            continue
        rows.append(evaluate(y_true[idx], y_prob[idx]))
    return pd.DataFrame(rows)


def summarize_bootstrap(boot: pd.DataFrame, point: dict[str, float]) -> dict[str, float]:
    """Point estimate plus bootstrap std and 95 % percentile interval per metric."""
    out = {}
    for m, v in point.items():
        out[m] = v
        out[f"{m}_std"] = float(boot[m].std(ddof=1))
        out[f"{m}_lo"] = float(boot[m].quantile(0.025))
        out[f"{m}_hi"] = float(boot[m].quantile(0.975))
    return out
