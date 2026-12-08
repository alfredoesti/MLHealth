"""Weis et al. (2022)-style evaluation protocol inside DRIAMS-A holdout_train (Task 6).

Question: are our CV numbers above Weis 2022 because of the evaluation scheme? This
module re-evaluates LR and LightGBM with *their* scheme, but only on development data:

- outer: `n_splits` random 80/20 train/test splits of `holdout_train`, grouped by patient
  and stratified by label (`splits.stratified_group_holdout`, seeds seed..seed+n-1);
- model selection: exhaustive grid search with `inner_splits`-fold CV on the outer
  training part (grouped by patient: `splits.stratified_group_cv_on_train`), scored by
  `metric` (Weis: AUROC); a configuration that fails to fit scores NaN and is skipped,
  as sklearn's GridSearchCV does with its default `error_score=np.nan`;
- refit of the best configuration on the whole outer training part, evaluation on the
  outer test part with the shared metrics (`metrics.evaluate`); mean +- std over splits.

Optional data filter (`exclude_workstations` in the config): drop spectra whose DRIAMS-A
`workstation` (read from `{year}_strat.csv`) is listed, e.g. `HospitalHygiene`, which the
authors' code excludes (`DRIAMSBooleanExpressionFilter('workstation != HospitalHygiene')`).

The grids, scaler search and `class_weight="balanced"` follow the authors' public code
(github.com/BorgwardtLab/maldi_amr, `amr_maldi_ml/models.py`); the authors use saga, the
committed configs use lbfgs (l2 / none) and liblinear (l1) instead (`solver`, `l1_solver`).
Deviation, required by the project rules: inner folds are grouped by patient.
The frozen test partitions are never read (`data.load_partition` refuses them).

Usage:
    python -m amr_maldi.weis_protocol --config configs/weis_protocol.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from amr_maldi.data import (
    DEFAULT_CACHE_DIR,
    REPO_ROOT,
    SPLITS_DIR,
    load_binned_spectra,
    load_partition,
    pair_dirname,
)
from amr_maldi.evaluation import fold_predictions, summarize
from amr_maldi.metrics import evaluate
from amr_maldi.paths import strat_csv
from amr_maldi.run import _git_commit, load_config, package_versions, split_hashes
from amr_maldi.splits import (
    assert_no_group_overlap,
    stratified_group_cv_on_train,
    stratified_group_holdout,
)

WEIS_MODELS = ("logreg", "lightgbm")
_SCORERS = {"auroc": roc_auc_score, "auprc": average_precision_score}


def outer_splits(
    groups: np.ndarray,
    labels: np.ndarray,
    n_splits: int = 10,
    test_size: float = 0.2,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """`n_splits` patient-grouped, label-stratified train/test splits (seeds seed+i)."""
    out = []
    for i in range(int(n_splits)):
        tr, te = stratified_group_holdout(groups, labels, test_size=test_size, seed=seed + i)
        assert_no_group_overlap(groups, tr, te)
        out.append((tr, te))
    return out


def expand_grid(grid: dict | list[dict]) -> list[dict]:
    """Cartesian product of a {param: [values]} grid (or a list of such grids), in order."""
    grids = grid if isinstance(grid, list) else [grid]
    configs = []
    for g in grids:
        keys = list(g)
        for values in itertools.product(*(g[k] for k in keys)):
            configs.append(dict(zip(keys, values, strict=True)))
    return configs


def filter_workstations(
    frame: pd.DataFrame, exclude: list[str] | None, site: str = "A"
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop rows whose workstation (from the site's `{year}_strat.csv`) is in `exclude`.

    Returns (filtered frame with a fresh index, {workstation: number of rows dropped}).
    Raises if a spectrum code is not found in the strat tables (no silent keep).
    """
    if not exclude:
        return frame.reset_index(drop=True), {}
    ws = pd.concat(
        [
            pd.read_csv(strat_csv(int(y), site), usecols=["code", "workstation"], low_memory=False)
            for y in sorted(frame["year"].unique())
        ]
    ).drop_duplicates("code")
    m = frame.merge(ws, on="code", how="left", validate="many_to_one")
    if m["workstation"].isna().any():
        raise ValueError(f"{int(m['workstation'].isna().sum())} codes have no workstation")
    drop = m["workstation"].isin(list(exclude)).to_numpy()
    counts = m.loc[drop, "workstation"].value_counts().to_dict()
    return frame.loc[~drop].reset_index(drop=True), {k: int(v) for k, v in counts.items()}


def build_weis_model(name: str, params: dict, fixed: dict | None = None, seed: int = 0):
    """Unfitted estimator for one grid point.

    logreg params: `scaler` ('none' | 'standard'), `C`, `penalty` ('l1' | 'l2' | 'none').
    The penalty is expressed with `l1_ratio` (and C=inf for 'none') because `penalty` is
    deprecated in scikit-learn >= 1.8. An optional `l1_solver` in `fixed` replaces
    `solver` for the l1 penalty (e.g. lbfgs cannot fit l1; liblinear can).
    lightgbm params go to LGBMClassifier unchanged.
    """
    params, fixed = dict(params), dict(fixed or {})
    if name == "logreg":
        scaler = params.pop("scaler", "none")
        penalty = params.pop("penalty", "l2")
        if penalty not in ("l1", "l2", "none"):
            raise ValueError(f"Unknown penalty '{penalty}'")
        l1_solver = fixed.pop("l1_solver", None)
        if penalty == "l1" and l1_solver is not None:
            fixed["solver"] = l1_solver
        if penalty == "none":
            params["C"] = np.inf
        params["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
        lr = LogisticRegression(**{"random_state": seed, **fixed, **params})
        if scaler == "standard":
            return make_pipeline(StandardScaler(), lr)
        if scaler == "none":
            return make_pipeline(lr)
        raise ValueError(f"Unknown scaler '{scaler}'")
    if name == "lightgbm":
        return LGBMClassifier(**{"random_state": seed, "verbose": -1, **fixed, **params})
    raise ValueError(f"Unknown Weis-protocol model '{name}'. Available: {WEIS_MODELS}")


def _score_one(name, params, fixed, seed, X, y, tr, va, metric) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_weis_model(name, params, fixed, seed).fit(X[tr], y[tr])
            prob = model.predict_proba(X[va])[:, 1]
        if not np.all(np.isfinite(prob)):
            return float("nan")
        return float(_SCORERS[metric](y[va], prob))
    except Exception:  # noqa: BLE001 - mirrors GridSearchCV(error_score=np.nan)
        return float("nan")


def select_params(
    name: str,
    grid: dict | list[dict],
    fixed: dict | None,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_idx: np.ndarray,
    *,
    inner_splits: int = 5,
    metric: str = "auroc",
    seed: int = 0,
    n_jobs: int = 1,
) -> tuple[dict, float, pd.DataFrame]:
    """Grid search with patient-grouped inner CV on `train_idx` only.

    Returns (best params, best mean inner score, table of every configuration).
    A configuration with any failed fold has a NaN mean and cannot be selected; ties
    keep the first configuration in grid order.
    """
    if metric not in _SCORERS:
        raise ValueError(f"Unknown metric '{metric}'")
    configs = expand_grid(grid)
    folds = stratified_group_cv_on_train(groups, y, train_idx, n_splits=inner_splits, seed=seed)
    for tr, va in folds:
        assert_no_group_overlap(groups, tr, va)
    jobs = [(c, f) for c in range(len(configs)) for f in range(len(folds))]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_score_one)(name, configs[c], fixed, seed, X, y, *folds[f], metric) for c, f in jobs
    )
    S = np.full((len(configs), len(folds)), np.nan)
    for (c, f), s in zip(jobs, scores, strict=True):
        S[c, f] = s
    mean = S.mean(axis=1)  # NaN if any fold failed
    if np.all(np.isnan(mean)):
        raise RuntimeError(f"Every {name} configuration failed in the inner CV")
    best = int(np.nanargmax(mean))
    table = pd.DataFrame(
        {
            "config": [json.dumps(c, default=str) for c in configs],
            f"inner_{metric}_mean": mean,
            "n_failed_folds": np.isnan(S).sum(axis=1),
        }
    )
    return configs[best], float(mean[best]), table


def run_weis_protocol(
    cfg: dict,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Run the protocol for every (pair, model) in `cfg`; write CSVs and run_info.json."""
    proto = cfg["protocol"]
    seed = int(cfg["seed"])
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    git_commit = _git_commit()
    rows, preds, grids = [], [], []
    excluded: dict[str, dict[str, int]] = {}
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        train, dropped = filter_workstations(
            load_partition(pair_dir, "holdout_train"),
            cfg.get("exclude_workstations"),
            cfg.get("site", "A"),
        )
        excluded[pair_dirname(pair["species"], pair["drug"])] = dropped
        X = load_binned_spectra(train["code"], train["year"], cfg.get("site", "A"), cache_dir)
        y = train["label"].astype(int).to_numpy()
        groups = train["group"].astype(str).to_numpy()
        splits = outer_splits(
            groups, y, int(proto["n_splits"]), float(proto.get("test_size", 0.2)), seed
        )
        tag = {"species": pair["species"], "drug": pair["drug"]}
        for model_name, spec in cfg["models"].items():
            for i, (tr, te) in enumerate(splits):
                params, inner, table = select_params(
                    model_name,
                    spec["grid"],
                    spec.get("fixed"),
                    X,
                    y,
                    groups,
                    tr,
                    inner_splits=int(proto.get("inner_splits", 5)),
                    metric=proto.get("metric", "auroc"),
                    seed=seed + i,
                    n_jobs=int(cfg.get("n_jobs", 1)),
                )
                model = build_weis_model(model_name, params, spec.get("fixed"), seed + i)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(X[tr], y[tr])
                prob = model.predict_proba(X[te])[:, 1]
                rows.append(
                    {
                        **tag,
                        "model": model_name,
                        "split": i,
                        "n_train": len(tr),
                        "n_test": len(te),
                        "prevalence_test": float(y[te].mean()),
                        **evaluate(y[te], prob),
                        "inner_score": inner,
                        "best_params": json.dumps(params, default=str),
                    }
                )
                p = fold_predictions(i, te, y[te], prob)
                p.insert(0, "code", train["code"].iloc[te].to_numpy())
                preds.append(p.assign(**tag, model=model_name))
                grids.append(table.assign(**tag, model=model_name, split=i))
                print(
                    f"[{cfg['name']}] {pair['species']} / {model_name}: split {i} done", flush=True
                )
    per_split = pd.DataFrame(rows)
    summary = summarize(
        per_split.rename(columns={"split": "fold"}), group_cols=["species", "drug", "model"]
    )
    per_split.to_csv(out_dir / "per_split.csv", index=False, lineterminator="\n")
    summary.to_csv(out_dir / "summary.csv", index=False, lineterminator="\n")
    pd.concat(grids, ignore_index=True).to_csv(
        out_dir / "grid_scores.csv", index=False, lineterminator="\n"
    )
    pd.concat(preds, ignore_index=True).to_csv(
        out_dir / "predictions.csv", index=False, lineterminator="\n"
    )
    info = {
        "config": cfg,
        "git_commit": git_commit,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "partitions_used": "holdout_train only (outer 80/20 splits inside it; no test data)",
        "excluded_by_workstation": excluded,
        "package_versions": package_versions(),
        "split_hashes": {
            pair_dirname(p["species"], p["drug"]): split_hashes(
                Path(splits_dir) / pair_dirname(p["species"], p["drug"])
            )
            for p in cfg["pairs"]
        },
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    summary = run_weis_protocol(load_config(args.config))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3))


if __name__ == "__main__":
    main()
