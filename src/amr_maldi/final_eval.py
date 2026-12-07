"""FINAL evaluation on frozen test sets (DRIAMS-A temporal 2018 and DRIAMS-B/C/D).

This is the only module allowed to load test partitions and their labels (CONTRIBUTING.md).
Every entry point requires `confirm=True`; it must only be run once the methods,
hyperparameter spaces and tuning budget are frozen, with the team's go-ahead.

- temporal: tune + fit on `temporal_train` (2015-2017), score `temporal_test` (2018),
  patient-level bootstrap.
- external: tune + fit on DRIAMS-A `holdout_train`, score each site in
  `external/{site}_test.csv`, spectrum-level bootstrap (no patient_no at B/C/D).
Labels are re-derived from the raw id tables with the same rules used for the splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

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
from amr_maldi.external import EXTERNAL_YEAR, label_columns, site_labels
from amr_maldi.labels import apply_labels
from amr_maldi.metrics import evaluate
from amr_maldi.models import build_model
from amr_maldi.paths import clean_csv, strat_csv
from amr_maldi.run import _git_commit, package_versions
from amr_maldi.tuning import select_and_fit

CONFIRM_MSG = (
    "Final evaluation reads frozen test data. Pass confirm=True only when methods and "
    "tuning are frozen and the team has agreed to run it."
)


def _require(confirm: bool) -> None:
    if confirm is not True:
        raise PermissionError(CONFIRM_MSG)


def load_frozen_test(path: str | Path, *, confirm: bool = False) -> pd.DataFrame:
    """Read a frozen test CSV (code, ... ; no labels)."""
    _require(confirm)
    return pd.read_csv(path)


def attach_labels(
    test: pd.DataFrame, site: str, species: str, drug: str, *, confirm: bool = False
) -> pd.DataFrame:
    """Add a `label` column from the site's id table (A: strat CSVs; B/C/D: clean CSV)."""
    _require(confirm)
    if site == "A":
        frames = [
            pd.read_csv(strat_csv(int(yr)), low_memory=False)
            for yr in sorted(test["year"].unique())
        ]
    else:
        frames = [pd.read_csv(clean_csv(EXTERNAL_YEAR, site), low_memory=False)]
    table = pd.concat(frames, ignore_index=True)
    table = table[table["species"] == species].copy()
    if site == "A":
        table["label"] = apply_labels(table, "species", drug, species).astype(float).to_numpy()
    else:  # the drug, or its proxy at this site (external.PROXY_LABELS)
        table["label"] = site_labels(table, species, label_columns(species, drug, site))
    lookup = table.dropna(subset=["label"]).drop_duplicates("code").set_index("code")["label"]
    out = test.copy()
    out["label"] = out["code"].map(lookup)
    if out["label"].isna().any():
        raise ValueError(f"{int(out['label'].isna().sum())} test spectra have no valid label")
    return out


def _fit(cfg: dict, model_name: str, spec: dict, X, y, groups, train_idx):
    fixed = spec.get("fixed") or {}
    tuning = cfg["tuning"]

    def build(params):
        return build_model(model_name, {**fixed, **params}, cfg["seed"])

    return select_and_fit(
        build,
        spec["space"],
        X,
        y,
        groups,
        train_idx,
        int(tuning["n_iter"]),
        int(cfg["seed"]),
        int(tuning.get("inner_splits", 5)),
        tuning.get("metric", "auprc"),
    )


def _predictions(test, pair, model_name, eval_set, prob, groups=False) -> pd.DataFrame:
    """Per-spectrum test predictions (code, [group], year, y_true, y_prob)."""
    cols = ["code", "group", "year"] if groups else ["code", "year"]
    out = test[cols].copy()
    out.insert(0, "eval_set", eval_set)
    out.insert(0, "model", model_name)
    out.insert(0, "drug", pair["drug"])
    out.insert(0, "species", pair["species"])
    out["y_true"] = test["label"].astype(int).to_numpy()
    out["y_prob"] = prob
    return out


def _out(rows, preds, return_predictions):
    df = pd.DataFrame(rows)
    if return_predictions:
        return df, pd.concat(preds, ignore_index=True)
    return df


def _score(y, prob, groups, n_boot, seed) -> dict:
    point = evaluate(y, prob)
    return summarize_bootstrap(bootstrap_metrics(y, prob, groups, n_boot, seed), point)


def final_temporal(
    cfg: dict,
    *,
    confirm: bool = False,
    splits_dir: str | Path = SPLITS_DIR,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    return_predictions: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Train on 2015-2017, evaluate on the frozen 2018 temporal test (patient bootstrap)."""
    _require(confirm)
    cfg = apply_budget(cfg)
    rows, preds = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        train = load_partition(pair_dir, "temporal_train")
        test = attach_labels(
            load_frozen_test(pair_dir / "temporal_test.csv", confirm=True),
            "A",
            pair["species"],
            pair["drug"],
            confirm=True,
        )
        X = load_binned_spectra(train["code"], train["year"], "A", cache_dir)
        Xt = load_binned_spectra(test["code"], test["year"], "A", cache_dir)
        y = train["label"].astype(int).to_numpy()
        groups = train["group"].astype(str).to_numpy()
        for model_name, spec in cfg["models"].items():
            train_idx = subsample_train(np.arange(len(y)), groups, train_fraction(cfg), cfg["seed"])
            model, params, _ = _fit(cfg, model_name, spec, X, y, groups, train_idx)
            prob = model.predict_proba(Xt)[:, 1]
            preds.append(_predictions(test, pair, model_name, "A_temporal_2018", prob, groups=True))
            rows.append(
                {
                    "species": pair["species"],
                    "drug": pair["drug"],
                    "model": model_name,
                    "eval_set": "A_temporal_2018",
                    "n": len(test),
                    "n_resistant": int(test["label"].sum()),
                    "best_params": json.dumps(params, default=str, sort_keys=True),
                    **_score(
                        test["label"].astype(int).to_numpy(),
                        prob,
                        test["group"].astype(str).to_numpy(),
                        int(cfg.get("n_boot", 1000)),
                        cfg["seed"],
                    ),
                }
            )
    return _out(rows, preds, return_predictions)


def final_external(
    cfg: dict,
    *,
    confirm: bool = False,
    splits_dir: str | Path = SPLITS_DIR,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
    return_predictions: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Train on DRIAMS-A holdout_train, evaluate on each external site (spectrum bootstrap)."""
    _require(confirm)
    cfg = apply_budget(cfg)
    rows, preds = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        meta = json.loads((pair_dir / "external" / "metadata.json").read_text(encoding="utf-8"))
        train = load_partition(pair_dir, "holdout_train")
        X = load_binned_spectra(train["code"], train["year"], "A", cache_dir)
        y = train["label"].astype(int).to_numpy()
        groups = train["group"].astype(str).to_numpy()
        for model_name, spec in cfg["models"].items():
            train_idx = subsample_train(np.arange(len(y)), groups, train_fraction(cfg), cfg["seed"])
            model, params, _ = _fit(cfg, model_name, spec, X, y, groups, train_idx)
            for site, info in meta["sites"].items():
                if info.get("available") is False:
                    continue
                test = attach_labels(
                    load_frozen_test(pair_dir / "external" / f"{site}_test.csv", confirm=True),
                    site,
                    pair["species"],
                    pair["drug"],
                    confirm=True,
                )
                Xt = load_binned_spectra(test["code"], test["year"], site, cache_dir)
                prob = model.predict_proba(Xt)[:, 1]
                preds.append(_predictions(test, pair, model_name, f"external_{site}", prob))
                rows.append(
                    {
                        "species": pair["species"],
                        "drug": pair["drug"],
                        "model": model_name,
                        "eval_set": f"external_{site}",
                        "n": len(test),
                        "n_resistant": int(test["label"].sum()),
                        "low_power": bool(info["low_power"]),
                        "label_source": info.get("label_source", pair["drug"]),
                        "best_params": json.dumps(params, default=str, sort_keys=True),
                        **_score(
                            test["label"].astype(int).to_numpy(),
                            prob,
                            None,
                            int(cfg.get("n_boot", 1000)),
                            cfg["seed"],
                        ),
                    }
                )
    return _out(rows, preds, return_predictions)


def write_results(
    df: pd.DataFrame,
    cfg: dict,
    mode: str,
    results_dir=REPO_ROOT / "results",
    predictions: pd.DataFrame | None = None,
):
    """Write results/<name>/final_<mode>.csv (+ final_<mode>_predictions.csv) and run info."""
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"final_{mode}.csv", index=False, lineterminator="\n")
    if predictions is not None:
        predictions.to_csv(
            out_dir / f"final_{mode}_predictions.csv", index=False, lineterminator="\n"
        )
    info = {"config": cfg, "git_commit": _git_commit(), "package_versions": package_versions()}
    (out_dir / f"final_{mode}_run_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out_dir
