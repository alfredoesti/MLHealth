"""Write the fixed hyper-parameters (per pair) of a non-tuning config from tuning results.

Rule (logbook Session 19): per pair and model, the configuration with the best inner AUPRC.
- temporal adaptation: from the m4_temporal_dev tuning on 2015-2016 (never holdout_train):
    python scripts/select_fixed_params.py --temporal results/m4_temporal_dev/temporal_dev.csv \
        --tuning-config configs/m4_temporal_dev.yaml --config configs/m4_adaptation_temporal.yaml
- hospital adaptation and M6: from the CV on holdout_train:
    python scripts/select_fixed_params.py \
        --cv results/baseline_tuned/cv_per_fold.csv results/m3_tuned/cv_per_fold.csv \
        --tuning-config configs/baseline_tuned.yaml configs/m3_tuned.yaml \
        --config configs/m4_adaptation_hospital.yaml configs/m6_interpret.yaml

The `models:` block must be the last top-level key of each target config: everything from
the `models:` line to the end of the file is replaced; the header and comments above stay.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from amr_maldi.fixed_params import models_block, select_from_cv, select_from_temporal

NOTE = "# Fixed per-pair parameters written by scripts/select_fixed_params.py"


def label(path: str) -> str:
    """'results/<run>/<file>' for a results file wherever it was read from."""
    p = Path(path)
    return f"results/{p.parent.name}/{p.name}"


def fixed_blocks(tuning_configs: list[str]) -> dict[str, dict]:
    fixed: dict[str, dict] = {}
    for path in tuning_configs:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for name, spec in cfg["models"].items():
            fixed[name] = dict((spec or {}).get("fixed", {}))
    return fixed


def replace_models(config_path: Path, block: dict, source: str) -> None:
    text = config_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("models:")]
    if len(starts) != 1:
        raise ValueError(f"{config_path}: expected exactly one top-level 'models:' line")
    cfg = yaml.safe_load(text)
    keys = list(cfg)
    if keys[-1] != "models":
        raise ValueError(f"{config_path}: 'models' must be the last top-level key")
    order = list(cfg["models"]) or list(block)
    block = {m: block[m] for m in order if m in block}
    missing = set(order) - set(block)
    if missing:
        raise KeyError(f"{config_path}: no tuning results for models {sorted(missing)}")
    head = "\n".join(line for line in lines[: starts[0]] if not line.startswith(NOTE))
    body = yaml.safe_dump({"models": block}, sort_keys=False, default_flow_style=None, width=100)
    note = f"# Fixed per-pair parameters written by scripts/select_fixed_params.py from {source}\n"
    config_path.write_text(head + "\n" + note + body, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cv", nargs="+", help="cv_per_fold.csv files (holdout_train CV)")
    src.add_argument("--temporal", help="temporal_dev.csv (tuning on 2015-2016)")
    ap.add_argument("--tuning-config", nargs="+", required=True)
    ap.add_argument("--config", nargs="+", required=True, help="configs to update")
    args = ap.parse_args(argv)
    fixed = fixed_blocks(args.tuning_config)
    if args.cv:
        per_fold = pd.concat([pd.read_csv(p) for p in args.cv], ignore_index=True)
        selected = select_from_cv(per_fold, fixed)
        source = ", ".join(label(p) for p in args.cv)
    else:
        selected = select_from_temporal(pd.read_csv(args.temporal), fixed)
        source = label(args.temporal)
    block = models_block(selected)
    for path in args.config:
        replace_models(Path(path), block, source)
        print(f"updated {path}")


if __name__ == "__main__":
    main()
