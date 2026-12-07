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

import yaml

from amr_maldi.final_eval import final_external, final_temporal, write_results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["temporal", "external"], required=True)
    parser.add_argument("--confirm-final-evaluation", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_final_evaluation:
        parser.error("refusing to touch test data without --confirm-final-evaluation")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run = final_temporal if args.mode == "temporal" else final_external
    df, preds = run(cfg, confirm=True, return_predictions=True)
    out = write_results(df, cfg, args.mode, predictions=preds)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
