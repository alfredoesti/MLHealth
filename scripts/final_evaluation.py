"""FINAL evaluation on frozen test sets. Do not run during development.

Usage (only with the team's go-ahead, once methods and tuning are frozen):
    python scripts/final_evaluation.py --config configs/m4_final.yaml --mode temporal \
        --confirm-final-evaluation
    python scripts/final_evaluation.py --config configs/m4_final.yaml --mode external \
        --confirm-final-evaluation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from amr_maldi.final_eval import final_external, final_temporal, write_results
from amr_maldi.selective import (
    apply_thresholds,
    check_threshold_coverage,
    check_threshold_source,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["temporal", "external"], required=True)
    parser.add_argument("--confirm-final-evaluation", action="store_true")
    parser.add_argument("--abstention-thresholds", help="thresholds CSV (development only)")
    args = parser.parse_args(argv)
    if not args.confirm_final_evaluation:
        parser.error("refusing to touch test data without --confirm-final-evaluation")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    thresholds = None
    if args.abstention_thresholds:  # checked before any test data is touched
        thresholds = pd.read_csv(args.abstention_thresholds)
        check_threshold_source(thresholds, args.mode)
        check_threshold_coverage(thresholds, cfg["pairs"], cfg["models"])
    run = final_temporal if args.mode == "temporal" else final_external
    df, preds = run(cfg, confirm=True, return_predictions=True)
    out = write_results(df, cfg, args.mode, predictions=preds)
    if thresholds is not None:
        ab = apply_thresholds(preds, thresholds)
        ab.to_csv(out / f"final_{args.mode}_abstention.csv", index=False, lineterminator="\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
