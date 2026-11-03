"""Patient-level splits. The only sanctioned way to split data in this project."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def group_kfold(
    groups: pd.Series | np.ndarray, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic K-fold where every patient/isolate code lands in a single fold."""
    groups = np.asarray(groups)
    dummy = np.zeros(len(groups))
    return [(tr, va) for tr, va in GroupKFold(n_splits=n_splits).split(dummy, groups=groups)]


def temporal_split(
    years: pd.Series | np.ndarray, groups: pd.Series | np.ndarray, test_year: int
) -> tuple[np.ndarray, np.ndarray]:
    """Train on years < test_year, test on test_year.

    Patients that appear in both periods are dropped from train so none is shared.
    """
    years = np.asarray(years)
    groups = np.asarray(groups)
    test_mask = years == test_year
    test_groups = set(groups[test_mask])
    train_mask = (years < test_year) & ~np.isin(groups, list(test_groups))
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask)


def assert_no_group_overlap(
    groups: pd.Series | np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray
) -> None:
    """Raise if any patient/isolate appears in both index sets."""
    groups = np.asarray(groups)
    shared = set(groups[idx_a]) & set(groups[idx_b])
    if shared:
        raise AssertionError(f"{len(shared)} groups appear in both sets (data leakage)")
