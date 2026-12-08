"""Paired fold-by-fold comparison of two CV runs (Task 1).

Example (untuned vs tuned, both run on the same machine):
    python scripts/ablation_compare.py \
        --a results/m2_ablation_untuned/cv_per_fold.csv \
        --b results/m2_ablation_tuned/cv_per_fold.csv \
        --label untuned_vs_tuned --out results/m2_ablation

Writes {label}_per_fold.csv (b - a per fold) and {label}_summary.csv. Development data
only: both inputs are CV results inside holdout_train.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from amr_maldi.ablation import paired_fold_differences, summarize_differences


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", required=True, help="cv_per_fold.csv of the reference run")
    p.add_argument("--b", required=True, help="cv_per_fold.csv of the compared run")
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    common = sorted(set(a["model"]) & set(b["model"]))
    a, b = a[a["model"].isin(common)], b[b["model"].isin(common)]
    diffs = paired_fold_differences(a, b)
    summary = summarize_differences(diffs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    diffs.to_csv(out / f"{args.label}_per_fold.csv", index=False, lineterminator="\n")
    summary.to_csv(out / f"{args.label}_summary.csv", index=False, lineterminator="\n")
    cols = ["species", "model", "auroc_a_mean", "auroc_b_mean", "auroc_diff_mean"]
    cols += ["auroc_diff_std", "auroc_folds_b_better", "auprc_diff_mean", "auprc_folds_b_better"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[cols].round(3))


if __name__ == "__main__":
    main()
