"""Run a cross-validation experiment from a YAML config.

Usage:
    python -m amr_maldi.run --config configs/baseline_cv.yaml

Only the stored CV folds (built inside `holdout_train`) are used; the frozen test
partitions are never read. Outputs go to results/<config name>/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amr_maldi.budget import apply_budget, subsample_train, train_fraction
from amr_maldi.data import (
    DEFAULT_CACHE_DIR,
    REPO_ROOT,
    SPLITS_DIR,
    load_binned_spectra,
    load_cv_folds,
    load_partition,
    pair_dirname,
)
from amr_maldi.evaluation import cross_validate, summarize
from amr_maldi.models import build_model, model_factory
from amr_maldi.tuning import tune_and_cross_validate

REQUIRED_KEYS = ("name", "seed", "pairs", "models")


def load_config(path: str | Path) -> dict:
    """Read and validate an experiment YAML."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"Config {path} is missing keys: {missing}")
    cfg.setdefault("site", "A")
    return cfg


def fold_indices(
    train_codes: pd.Series, folds: list[tuple[pd.DataFrame, pd.DataFrame]]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map each fold's codes to row positions in the holdout_train matrix."""
    if train_codes.duplicated().any():
        raise ValueError("Duplicate spectrum codes in holdout_train")
    pos = pd.Series(np.arange(len(train_codes)), index=train_codes.to_numpy())
    out = []
    for tr, va in folds:
        missing = set(tr["code"]).union(va["code"]) - set(pos.index)
        if missing:
            raise ValueError(f"{len(missing)} fold codes are not in holdout_train")
        out.append((pos[tr["code"]].to_numpy(), pos[va["code"]].to_numpy()))
    return out


def package_versions() -> dict[str, str]:
    """Versions of the packages that determine the numbers."""
    import lightgbm
    import sklearn

    return {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
    }


def split_hashes(pair_dir: str | Path) -> dict[str, str]:
    """SHA-256 values of the development split files (ties a run to a split version)."""
    meta = json.loads((Path(pair_dir) / "metadata.json").read_text(encoding="utf-8"))
    return {k: v for k, v in meta.get("sha256", {}).items() if "test" not in k}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def evaluate_model(
    model_name: str,
    spec: dict | None,
    cfg: dict,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plain CV with fixed params, or nested equal-effort tuning if `spec` has a `space`.

    Returns (per-fold metrics, out-of-fold predictions).

    spec forms: {param: value, ...} (fixed) or {"fixed": {...}, "space": {...}} (tuned
    with the shared `cfg["tuning"]` budget: n_iter, inner_splits, metric).
    """
    spec = dict(spec or {})
    if "space" not in spec:
        return cross_validate(
            model_factory(model_name, spec, cfg["seed"]), X, y, folds, return_predictions=True
        )
    if "tuning" not in cfg:
        raise ValueError(f"Model '{model_name}' has a search space but the config has no 'tuning'")
    fixed = spec.get("fixed") or {}
    tuning = cfg["tuning"]

    def build(params: dict):
        return build_model(model_name, {**fixed, **params}, cfg["seed"])

    return tune_and_cross_validate(
        build,
        spec["space"],
        X,
        y,
        groups,
        folds,
        n_iter=int(tuning["n_iter"]),
        seed=int(cfg["seed"]),
        inner_splits=int(tuning.get("inner_splits", 5)),
        metric=tuning.get("metric", "auprc"),
        return_predictions=True,
    )


def label_predictions(preds: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the `row` position by the spectrum's code, patient group and year.

    `frame` is the partition the matrix was built from (row i = frame.iloc[i]).
    """
    meta = frame.iloc[preds["row"].to_numpy()][["code", "group", "year"]].reset_index(drop=True)
    out = pd.concat([meta, preds.drop(columns="row").reset_index(drop=True)], axis=1)
    if not np.array_equal(
        out["y_true"].to_numpy(), frame["label"].iloc[preds["row"]].astype(int).to_numpy()
    ):
        raise ValueError("Prediction rows do not match the partition labels")
    return out


def run_experiment(
    cfg: dict,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Run every (pair, model) in the config with CV; write per-fold and summary CSVs."""
    cfg = apply_budget(cfg)
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit()  # captured at start: the code that actually ran

    per_fold, predictions = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        train = load_partition(pair_dir, "holdout_train")
        folds = fold_indices(train["code"], load_cv_folds(pair_dir))
        X = load_binned_spectra(train["code"], train["year"], cfg["site"], cache_dir)
        y = train["label"].astype(int).to_numpy()
        groups = train["group"].astype(str).to_numpy()
        # Reduced mode: fewer training patients per fold, validation folds untouched.
        frac = train_fraction(cfg)
        folds = [
            (subsample_train(tr, groups, frac, cfg["seed"] + i), va)
            for i, (tr, va) in enumerate(folds)
        ]
        for model_name, spec in cfg["models"].items():
            df, preds = evaluate_model(model_name, spec, cfg, X, y, groups, folds)
            preds = label_predictions(preds, train)
            for d in (df, preds):
                d.insert(0, "model", model_name)
                d.insert(0, "drug", pair["drug"])
                d.insert(0, "species", pair["species"])
            per_fold.append(df)
            predictions.append(preds)
            print(f"[{cfg['name']}] {pair['species']} / {pair['drug']} / {model_name}: done")

    per_fold_df = pd.concat(per_fold, ignore_index=True)
    summary = summarize(per_fold_df, group_cols=["species", "drug", "model"])
    per_fold_df.to_csv(out_dir / "cv_per_fold.csv", index=False, lineterminator="\n")
    summary.to_csv(out_dir / "cv_summary.csv", index=False, lineterminator="\n")
    # Out-of-fold P(resistant) per validation spectrum (for calibration, abstention,
    # reliability diagrams and paired comparisons).
    pd.concat(predictions, ignore_index=True).to_csv(
        out_dir / "cv_predictions.csv", index=False, lineterminator="\n"
    )
    run_info = {
        "config": cfg,
        "git_commit": git_commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partitions_used": "cv_fold*_train / cv_fold*_val inside holdout_train (no test data)",
        "package_versions": package_versions(),
        "split_hashes": {
            pair_dirname(p["species"], p["drug"]): split_hashes(
                Path(splits_dir) / pair_dirname(p["species"], p["drug"])
            )
            for p in cfg["pairs"]
        },
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Path to an experiment YAML")
    args = parser.parse_args(argv)
    summary = run_experiment(load_config(args.config))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3))


if __name__ == "__main__":
    main()
