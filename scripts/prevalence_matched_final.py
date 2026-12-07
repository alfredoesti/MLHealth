"""Pre-registered development-vs-final comparison at matched prevalence (logbook Session 24).

Run once, after the final evaluation, from saved predictions:
    python scripts/prevalence_matched_final.py --out results/m4_final

Development predictions: holdout_train CV out-of-fold predictions (baseline_tuned, m3_tuned)
for the external sites B/C/D, and the 2017 out-of-time predictions of the 2015-2016 models
(m4_temporal_dev) for 2018. The development AUPRC is recomputed after subsampling the
development predictions to the prevalence of each final set (200 repetitions, seed 42).
Writes prevalence_matched.csv (aggregates only).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from amr_maldi.data import REPO_ROOT
from amr_maldi.shortcut_check import dev_vs_final_table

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
    ap.add_argument("--final-dir", default=str(RESULTS / "m4_final"))
    ap.add_argument("--out", default=str(RESULTS / "m4_final"))
    ap.add_argument("--n-rep", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    final_dir, out = Path(args.final_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cv = pd.concat([pd.read_csv(p) for p in args.cv], ignore_index=True)
    temporal = pd.read_csv(args.temporal)
    temporal = temporal[temporal["eval_set"] == "out_of_time"]
    external = pd.read_csv(final_dir / "final_external_predictions.csv")
    final_2018 = pd.read_csv(final_dir / "final_temporal_predictions.csv")

    table = pd.concat(
        [
            dev_vs_final_table(temporal, final_2018, args.n_rep, args.seed).assign(
                dev_set="2017_out_of_time"
            ),
            dev_vs_final_table(cv, external, args.n_rep, args.seed).assign(
                dev_set="holdout_train_cv"
            ),
        ],
        ignore_index=True,
    )
    table.to_csv(out / "prevalence_matched.csv", index=False, lineterminator="\n")
    cols = ["species", "model", "eval_set", "auprc_dev", "auprc_dev_matched", "auprc_final"]
    print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
