"""Build the comparison table with Weis et al. (2022) from saved CV summaries.

Usage (after the CV runs; needs no DRIAMS data):
    python scripts/weis_comparison.py \
        --summary results/baseline_tuned/cv_summary.csv results/m3_tuned/cv_summary.csv \
        --out results/weis_comparison

Writes weis_comparison.csv and weis_comparison.md. Prevalence per pair is taken
from data/splits/*/metadata.json (holdout_train), never from the test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from amr_maldi.data import REPO_ROOT, SPLITS_DIR
from amr_maldi.weis_comparison import (
    comparison_table,
    load_reference,
    load_summaries,
    to_markdown,
)


def train_prevalence(splits_dir: Path = SPLITS_DIR) -> pd.DataFrame:
    rows = []
    for meta_path in sorted(Path(splits_dir).glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append(
            {
                **meta["pair"],
                "prevalence": meta["partitions"]["holdout_train"]["prevalence"],
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", nargs="+", required=True, help="cv_summary.csv files")
    parser.add_argument(
        "--reference", default=str(REPO_ROOT / "configs" / "weis2022_reference.yaml")
    )
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "weis_comparison"))
    parser.add_argument("--splits-dir", default=str(SPLITS_DIR))
    args = parser.parse_args(argv)

    reference, source = load_reference(args.reference)
    prev = train_prevalence(Path(args.splits_dir))
    table = comparison_table(
        load_summaries(args.summary), reference, prevalence=prev if len(prev) else None
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "weis_comparison.csv", index=False, lineterminator="\n")
    (out / "weis_comparison.md").write_text(to_markdown(table, source), encoding="utf-8")
    print(to_markdown(table, source))


if __name__ == "__main__":
    main()
