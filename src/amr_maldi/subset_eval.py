"""Per-fold metrics of out-of-fold predictions on a subset of spectra (Task 2).

Used to ask how much of a CV result comes from one kind of sample, e.g. screening
isolates (DRIAMS-A workstation `HospitalHygiene`), by scoring the same predictions on
all validation spectra and on the subset that excludes them. Development data only
(out-of-fold predictions of the CV inside holdout_train).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from amr_maldi.metrics import evaluate
from amr_maldi.paths import strat_csv


def workstations(codes: pd.Series, years: pd.Series, site: str = "A") -> pd.Series:
    """DRIAMS workstation of each spectrum code (from `{year}_strat.csv`), aligned to `codes`.

    Raises if a code is missing from the strat tables.
    """
    ws = pd.concat(
        [
            pd.read_csv(strat_csv(int(y), site), usecols=["code", "workstation"], low_memory=False)
            for y in sorted(pd.unique(years))
        ]
    ).drop_duplicates("code")
    out = pd.Series(np.asarray(codes)).map(ws.set_index("code")["workstation"])
    if out.isna().any():
        raise ValueError(f"{int(out.isna().sum())} codes have no workstation")
    return out.set_axis(codes.index)


def subset_fold_metrics(
    preds: pd.DataFrame, keep: np.ndarray, label: str, by=("species", "drug", "model", "fold")
) -> pd.DataFrame:
    """`metrics.evaluate` per group on the rows where `keep` is True.

    `preds` needs y_true and y_prob plus the `by` columns. Adds n, n_resistant and the
    subset `label`. A group with a single class in the subset gets NaN AUROC/AUPRC.
    """
    keep = np.asarray(keep, dtype=bool)
    if keep.shape[0] != len(preds):
        raise ValueError("keep must have one entry per prediction row")
    rows = []
    for key, d in preds[keep].groupby(list(by), sort=True):
        y, p = d["y_true"].to_numpy(int), d["y_prob"].to_numpy(float)
        if len(np.unique(y)) < 2:
            m = {k: float("nan") for k in ("auroc", "auprc", "sens_at_spec90", "ece", "brier")}
        else:
            m = evaluate(y, p)
        rows.append(
            {
                **dict(zip(by, key, strict=True)),
                "subset": label,
                "n": len(d),
                "n_resistant": int(y.sum()),
                **m,
            }
        )
    return pd.DataFrame(rows)
