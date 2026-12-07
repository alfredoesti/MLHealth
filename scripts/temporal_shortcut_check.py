"""Temporal-shortcut check on saved development predictions (no test data).

Usage (after baseline_tuned, m3_tuned and m4_temporal_dev):
    python scripts/temporal_shortcut_check.py --out results/temporal_shortcut

Writes cv_within_year.csv (pooled vs within-year AUROC and year-only AUROC, CV on
holdout_train) and temporal_prevalence_matched.csv (in-time vs out-of-time AUPRC with the
in-time set matched to the out-of-time prevalence). See amr_maldi.shortcut_check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from amr_maldi.data import REPO_ROOT
from amr_maldi.shortcut_check import (
    temporal_prevalence_table,
    within_year_auroc,
    year_prior_auroc,
)

RESULTS = REPO_ROOT / "results"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--cv",
        nargs="+",
        default=[
            str(RESULTS / "baseline_tuned" / "cv_predictions.csv"),
            str(RESULTS / "m3_tuned" / "cv_predictions.csv"),
        ],
    )
    ap.add_argument(
        "--temporal", default=str(RESULTS / "m4_temporal_dev" / "temporal_dev_predictions.csv")
    )
    ap.add_argument("--out", default=str(RESULTS / "temporal_shortcut"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cv = pd.concat([pd.read_csv(p) for p in args.cv], ignore_index=True)
    table = within_year_auroc(cv).merge(year_prior_auroc(cv), on=["species", "drug", "model"])
    table.to_csv(out / "cv_within_year.csv", index=False, lineterminator="\n")
    temporal = temporal_prevalence_table(pd.read_csv(args.temporal), seed=args.seed)
    temporal.to_csv(out / "temporal_prevalence_matched.csv", index=False, lineterminator="\n")
    cols = ["species", "model", "pooled_auroc", "within_year_auroc", "year_prior_auroc"]
    print(table[cols].round(3).to_string(index=False))
    cols = ["species", "model", "auprc_drop_raw", "auprc_drop_matched"]
    print(temporal[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
