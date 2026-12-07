"""M4 development experiment: what is lost when the data move forward in time?

Uses only development data: `temporal_train` (2015-2017) restricted to codes that are
also in `holdout_train`, so DRIAMS-A's internal hold-out test is never touched.

Design (per pair and method, same tuning budget as M2/M3):
  - train pool  = `train_years` (2015-2016) minus an in-time hold-out of patients;
  - in-time     = held-out patients from `train_years` (same period, unseen patients);
  - out-of-time = `val_year` (2017).
The same fitted model is scored on both; degradation = out-of-time minus in-time,
with patient-level bootstrap intervals. The frozen 2018 temporal test is NOT used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from amr_maldi.budget import apply_budget, subsample_train, train_fraction
from amr_maldi.data import (
    DEFAULT_CACHE_DIR,
    REPO_ROOT,
    SPLITS_DIR,
    load_binned_spectra,
    load_partition,
    pair_dirname,
)
from amr_maldi.evaluation import bootstrap_metrics, summarize_bootstrap
from amr_maldi.metrics import evaluate
from amr_maldi.models import build_model
from amr_maldi.run import _git_commit, package_versions
from amr_maldi.tuning import select_and_fit


def development_temporal_frame(pair_dir: str | Path) -> pd.DataFrame:
    """temporal_train rows whose codes are also in holdout_train (no A test spectra)."""
    temporal = load_partition(pair_dir, "temporal_train")
    holdout_train_codes = set(load_partition(pair_dir, "holdout_train")["code"])
    return temporal[temporal["code"].isin(holdout_train_codes)].reset_index(drop=True)


def temporal_dev_split(
    years: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_years: list[int],
    val_year: int,
    in_time_splits: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train, in_time, out_of_time) positions.

    in_time is one stratified patient-grouped fold (~1/in_time_splits) of the
    train-year rows; its patients never appear in train. Train-year rows of patients
    that also appear in `val_year` are dropped.
    """
    years, y, groups = np.asarray(years), np.asarray(y), np.asarray(groups)
    out_time = np.flatnonzero(years == val_year)
    # Patients that come back in val_year leave the training pool (as in
    # splits.temporal_split), so no patient is in both train and out-of-time.
    pool = np.flatnonzero(np.isin(years, train_years) & ~np.isin(groups, groups[out_time]))
    sgkf = StratifiedGroupKFold(n_splits=in_time_splits, shuffle=True, random_state=seed)
    tr, it = next(sgkf.split(np.zeros(len(pool)), y[pool], groups[pool]))
    train, in_time = pool[tr], pool[it]
    leaked = set(groups[train]) & (set(groups[in_time]) | set(groups[out_time]))
    if leaked:
        raise ValueError(f"{len(leaked)} patients shared between train and evaluation sets")
    return train, in_time, out_time


def degradation(
    y: np.ndarray,
    prob: np.ndarray,
    groups: np.ndarray,
    in_time: np.ndarray,
    out_time: np.ndarray,
    n_boot: int,
    seed: int,
) -> list[dict]:
    """In-time and out-of-time metrics (patient bootstrap) and their difference."""
    rows, boots = [], {}
    for name, idx in (("in_time", in_time), ("out_of_time", out_time)):
        point = evaluate(y[idx], prob[idx])
        boots[name] = bootstrap_metrics(y[idx], prob[idx], groups[idx], n_boot, seed)
        rows.append({"eval_set": name, "n": len(idx), **summarize_bootstrap(boots[name], point)})
    n = min(len(boots["in_time"]), len(boots["out_of_time"]))
    b_in = boots["in_time"].iloc[:n].reset_index(drop=True)
    b_out = boots["out_of_time"].iloc[:n].reset_index(drop=True)
    point = {m: rows[1][m] - rows[0][m] for m in b_in.columns}
    rows.append(
        {
            "eval_set": "delta_out_minus_in",
            "n": None,  # not a sample size; see n_boot_pairs
            "n_boot_pairs": n,
            **summarize_bootstrap(b_out - b_in, point),
        }
    )
    return rows


def run_temporal_dev(
    cfg: dict,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Run the temporal development experiment for every pair and method in `cfg`."""
    cfg = apply_budget(cfg)
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit()
    t, tuning = cfg["temporal"], cfg["tuning"]
    rows, predictions = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        df = development_temporal_frame(pair_dir)
        X = load_binned_spectra(df["code"], df["year"], cfg.get("site", "A"), cache_dir)
        y = df["label"].astype(int).to_numpy()
        groups = df["group"].astype(str).to_numpy()
        train, in_time, out_time = temporal_dev_split(
            df["year"].to_numpy(),
            y,
            groups,
            t["train_years"],
            t["val_year"],
            t.get("in_time_splits", 5),
            cfg["seed"],
        )
        train = subsample_train(train, groups, train_fraction(cfg), cfg["seed"])
        for model_name, spec in cfg["models"].items():
            fixed = spec.get("fixed") or {}

            def build(params, _name=model_name, _fixed=fixed):
                return build_model(_name, {**_fixed, **params}, cfg["seed"])

            model, params, _ = select_and_fit(
                build,
                spec["space"],
                X,
                y,
                groups,
                train,
                int(tuning["n_iter"]),
                int(cfg["seed"]),
                int(tuning.get("inner_splits", 5)),
                tuning.get("metric", "auprc"),
            )
            prob = np.zeros(len(y))
            evaluated = np.concatenate([in_time, out_time])
            prob[evaluated] = model.predict_proba(X[evaluated])[:, 1]
            for name, idx in (("in_time", in_time), ("out_of_time", out_time)):
                predictions.append(
                    df.iloc[idx][["code", "group", "year"]].assign(
                        species=pair["species"],
                        drug=pair["drug"],
                        model=model_name,
                        eval_set=name,
                        y_true=y[idx],
                        y_prob=prob[idx],
                    )
                )
            for r in degradation(
                y, prob, groups, in_time, out_time, int(t.get("n_boot", 1000)), cfg["seed"]
            ):
                rows.append(
                    {
                        "species": pair["species"],
                        "drug": pair["drug"],
                        "model": model_name,
                        "n_train": len(train),
                        "best_params": json.dumps(params, default=str, sort_keys=True),
                        **r,
                    }
                )
            print(f"[{cfg['name']}] {pair['species']} / {pair['drug']} / {model_name}: done")
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "temporal_dev.csv", index=False, lineterminator="\n")
    pred_cols = ["species", "drug", "model", "eval_set", "code", "group", "year"]
    pd.concat(predictions, ignore_index=True)[[*pred_cols, "y_true", "y_prob"]].to_csv(
        out_dir / "temporal_dev_predictions.csv", index=False, lineterminator="\n"
    )
    info = {
        "config": cfg,
        "git_commit": git_commit,
        "package_versions": package_versions(),
        "partitions_used": "temporal_train restricted to holdout_train codes (2015-2017)",
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M4 temporal development experiment")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = run_temporal_dev(cfg)
    cols = ["species", "model", "eval_set", "auroc", "auprc", "ece"]
    print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
