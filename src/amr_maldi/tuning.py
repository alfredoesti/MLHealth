"""Equal-effort hyperparameter tuning nested inside each outer CV training fold.

Protocol (identical for every method, so comparisons are fair):
  for each outer fold (train_fold, val_fold):
    1. split train_fold once into inner-train / inner-val by patient group
       (StratifiedGroupKFold, first split -> ~1/inner_splits of the groups);
    2. sample `n_iter` configurations from the method's search space (seeded);
    3. fit each on inner-train, score `metric` on inner-val;
    4. refit the best configuration on the whole train_fold, evaluate on val_fold.
The outer validation fold is never seen during selection, and test data never.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from amr_maldi.evaluation import fold_predictions
from amr_maldi.metrics import evaluate

DISTRIBUTIONS = ("loguniform", "uniform", "int", "choice")


def sample_configs(space: dict, n_iter: int, seed: int) -> list[dict]:
    """Draw `n_iter` configurations from a YAML-style search space.

    Each entry is {name: {"loguniform": [lo, hi]}} | {"uniform": [lo, hi]} |
    {"int": [lo, hi]} (inclusive) | {"choice": [v1, v2, ...]}.
    """
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n_iter):
        cfg = {}
        for name, spec in space.items():
            if len(spec) != 1 or next(iter(spec)) not in DISTRIBUTIONS:
                raise ValueError(f"Bad search-space entry for '{name}': {spec}")
            kind, args = next(iter(spec.items()))
            if kind == "loguniform":
                cfg[name] = float(math.exp(rng.uniform(math.log(args[0]), math.log(args[1]))))
            elif kind == "uniform":
                cfg[name] = float(rng.uniform(args[0], args[1]))
            elif kind == "int":
                cfg[name] = int(rng.integers(args[0], args[1] + 1))
            else:
                choice = args[int(rng.integers(len(args)))]
                cfg[name] = tuple(choice) if isinstance(choice, list) else choice
        configs.append(cfg)
    return configs


def inner_split(
    y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """One stratified, patient-grouped inner train/val split (positions into y)."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(np.zeros(len(y)), y, groups))
    if len(np.unique(y[va])) < 2:
        raise ValueError("Inner validation split has a single class")
    return tr, va


def select_and_fit(
    build: Callable[[dict], object],
    space: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    n_iter: int,
    seed: int,
    inner_splits: int = 5,
    metric: str = "auprc",
) -> tuple[object, dict, float]:
    """Select a configuration on one inner split of `train_idx`, refit on all of it.

    Returns (fitted model, best params, inner score). Only rows in train_idx are used.
    """
    train_idx = np.asarray(train_idx)
    groups = np.asarray(groups)
    itr, iva = inner_split(y[train_idx], groups[train_idx], inner_splits, seed)
    itr, iva = train_idx[itr], train_idx[iva]
    configs = sample_configs(space, n_iter, seed)
    scores = []
    for params in configs:
        model = build(params)
        model.fit(X[itr], y[itr])
        scores.append(evaluate(y[iva], model.predict_proba(X[iva])[:, 1])[metric])
    best = int(np.nanargmax(scores))
    model = build(configs[best])
    model.fit(X[train_idx], y[train_idx])
    return model, configs[best], float(scores[best])


def tune_and_cross_validate(
    build: Callable[[dict], object],
    space: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    n_iter: int,
    seed: int,
    inner_splits: int = 5,
    metric: str = "auprc",
    *,
    return_predictions: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Nested tuning + outer CV. `build(params)` returns a fresh unfitted model.

    Returns one row per outer fold with the outer-validation metrics, the inner score
    of the selected configuration and the selected params (JSON). With
    `return_predictions=True` also returns the out-of-fold predictions.
    """
    rows, preds = [], []
    for i, (tr, va) in enumerate(folds):
        if np.intersect1d(tr, va).size:
            raise ValueError(f"Fold {i}: train and validation indices overlap")
        model, params, inner = select_and_fit(
            build, space, X, y, groups, tr, n_iter, seed + i, inner_splits, metric
        )
        prob = model.predict_proba(X[va])[:, 1]
        rows.append(
            {
                "fold": i,
                "n_train": len(tr),
                "n_val": len(va),
                **evaluate(y[va], prob),
                f"inner_{metric}": inner,
                "best_params": json.dumps(params, default=str, sort_keys=True),
            }
        )
        preds.append(fold_predictions(i, va, y[va], prob))
    per_fold = pd.DataFrame(rows)
    if return_predictions:
        return per_fold, pd.concat(preds, ignore_index=True)
    return per_fold
