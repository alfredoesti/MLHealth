"""Abstention thresholds for the final evaluation, from development predictions only.

Team decision (logbook Session 19): thresholds are chosen on the full development
predictions and applied unchanged to the final test predictions.
- external sites (models trained on holdout_train): CV predictions on holdout_train;
- temporal 2018 (models trained on temporal_train): the m4_temporal_dev predictions
  (2015-2017 only; holdout_train contains 2018 spectra and must not be used here).

Usage:
    python scripts/abstention_thresholds.py --config configs/m5_trust.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from amr_maldi.data import REPO_ROOT
from amr_maldi.selective import thresholds_from_predictions

RESULTS = REPO_ROOT / "results"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "m5_trust.yaml"))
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
    ap.add_argument("--out", default=str(RESULTS / "m5_trust"))
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    policies = cfg["abstention"]["policies"]
    min_calls = int(cfg["abstention"].get("min_calls", 10))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv = pd.concat([pd.read_csv(p) for p in args.cv], ignore_index=True)
    temporal = pd.read_csv(args.temporal)
    if (temporal["year"] >= 2018).any():
        raise ValueError("temporal development predictions must not contain 2018 spectra")
    for name, preds in (("external", cv), ("temporal", temporal)):
        t = thresholds_from_predictions(preds, policies, min_calls)
        path = out / f"final_thresholds_{name}.csv"
        t.to_csv(path, index=False, lineterminator="\n")
        print(f"wrote {path} ({len(t)} rows)")


if __name__ == "__main__":
    main()
