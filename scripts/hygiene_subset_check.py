"""How much of the CV result comes from screening isolates (HospitalHygiene)? (Task 2)

    python scripts/hygiene_subset_check.py \
        --predictions results/m2_ablation_tuned/cv_predictions.csv --out results/weis_comparison

Scores the same out-of-fold predictions (CV inside holdout_train, development data only)
on all validation spectra and on the validation spectra whose DRIAMS-A workstation is
not `HospitalHygiene` (the authors of Weis 2022 exclude that workstation). The models are
NOT retrained: this measures performance on clinical (non-screening) isolates of models
trained with screening isolates included. Writes hygiene_subset_per_fold.csv and
hygiene_subset_summary.csv (mean +- std over folds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.evaluation import summarize
from amr_maldi.subset_eval import subset_fold_metrics, workstations

EXCLUDED = "HospitalHygiene"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--predictions", required=True, nargs="+", help="cv_predictions.csv files")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    per_fold = []
    for path in args.predictions:
        preds = pd.read_csv(path)
        preds["workstation"] = workstations(preds["code"], preds["year"]).to_numpy()
        run = Path(path).parent.name
        clinical = (preds["workstation"] != EXCLUDED).to_numpy()
        everything = np.ones(len(preds), dtype=bool)
        for label, keep in (("all", everything), (f"without_{EXCLUDED}", clinical)):
            per_fold.append(subset_fold_metrics(preds, keep, label).assign(run=run))
    per_fold = pd.concat(per_fold, ignore_index=True)
    summary = summarize(
        per_fold.drop(columns=["n", "n_resistant"]),
        group_cols=["run", "species", "drug", "model", "subset"],
    )
    counts = per_fold.groupby(["run", "species", "drug", "model", "subset"], as_index=False)[
        ["n", "n_resistant"]
    ].sum()
    summary = summary.merge(counts, on=["run", "species", "drug", "model", "subset"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_fold.to_csv(out / "hygiene_subset_per_fold.csv", index=False, lineterminator="\n")
    summary.to_csv(out / "hygiene_subset_summary.csv", index=False, lineterminator="\n")
    cols = ["run", "species", "model", "subset", "n", "n_resistant", "auroc_mean", "auprc_mean"]
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summary[cols].round(3))


if __name__ == "__main__":
    main()
