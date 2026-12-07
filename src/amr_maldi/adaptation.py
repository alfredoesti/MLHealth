"""RQ-c (M4): can simple domain adaptation or fine-tuning with a few target spectra
recover the performance lost in time or across hospitals?

Setting: a model trained on a SOURCE (early years / DRIAMS-A) is applied to a TARGET
(a later year / another hospital). The target is split once per repeat into an
evaluation part (fixed for all sizes) and an adaptation pool; for each size k the
first k pool spectra (by patient, stratified so both classes appear) are "labelled".

Strategies (identical for every model, with the same fixed hyper-parameters):
  - source_only:   no adaptation (k is ignored);
  - align_means:   unsupervised: shift target spectra so their mean matches the source
                   mean (uses the unlabelled pool only; k is ignored);
  - recalibrate:   source model + Platt recalibration fitted on the k labelled target
                   spectra (fixes calibration/prevalence shift, not ranking);
  - pooled:        retrain on source + k target spectra repeated `target_weight` times
                   (model-agnostic "fine-tuning" by up-weighting the new site);
  - target_only:   train only on the k target spectra (how far do k spectra go alone?).

Two experiments:
  - `run_temporal_adaptation` (development, no test data): source = 2015-2016 training
    pool of the M4 temporal development split, target = 2017.
  - `run_hospital_adaptation` (FINAL, gated): source = DRIAMS-A holdout_train, target =
    the frozen DRIAMS-B/C/D test spectra. It uses part of the external test set for
    adaptation, so it needs confirm=True like the rest of the final evaluation, and the
    zero-shot result of `final_eval.final_external` remains the official B/C/D number.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from amr_maldi.budget import apply_budget, subsample_train, train_fraction
from amr_maldi.calibration import fit_apply
from amr_maldi.data import (
    DEFAULT_CACHE_DIR,
    REPO_ROOT,
    SPLITS_DIR,
    load_binned_spectra,
    pair_dirname,
)
from amr_maldi.fixed_params import resolve_models
from amr_maldi.metrics import evaluate
from amr_maldi.models import build_model
from amr_maldi.run import _git_commit, package_versions

STRATEGIES = ("source_only", "align_means", "recalibrate", "pooled", "target_only")
LABEL_FREE = ("source_only", "align_means")


def split_target(
    y: np.ndarray, groups: np.ndarray, eval_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split target positions into (evaluation, ordered adaptation pool) by patient.

    The pool is returned in a random order that alternates classes at patient level
    (round-robin over resistant / susceptible patients), so that its first k spectra
    contain both classes as early as possible and every larger k extends a smaller one.
    """
    y, groups = np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    # a patient counts as resistant if any of its spectra is resistant
    res = np.array([y[groups == g].max() for g in uniq])
    eval_g, pool_g = [], []
    for cls in (0, 1):
        g = rng.permutation(uniq[res == cls])
        n_eval = int(round(eval_fraction * len(g)))
        eval_g += list(g[:n_eval])
        pool_g.append(list(g[n_eval:]))
    order = []
    for pair in zip(*(p + [None] * (max(map(len, pool_g)) - len(p)) for p in pool_g), strict=True):
        order += [g for g in pair if g is not None]
    eval_idx = np.flatnonzero(np.isin(groups, eval_g))
    pool_idx = np.concatenate([np.flatnonzero(groups == g) for g in order]) if order else []
    return eval_idx, np.asarray(pool_idx, dtype=int)


def fit_params(model_name: str, params: dict, y: np.ndarray) -> dict:
    """Parameters for one fit, with the MLP's internal early stopping turned off when
    its stratified validation split cannot be drawn from `y`.

    sklearn's MLPClassifier(early_stopping=True) holds out ceil(validation_fraction * n)
    samples with a stratified split, which needs at least one sample per class on each
    side and two samples in every class. With only a few labelled target spectra
    (e.g. `target_only` at size 10) that split is impossible and the fit crashes.
    Every other parameter is left unchanged.
    """
    if model_name != "mlp" or not params.get("early_stopping", False):
        return params
    _, counts = np.unique(np.asarray(y), return_counts=True)
    n, n_classes = int(counts.sum()), len(counts)
    n_val = int(np.ceil(params.get("validation_fraction", 0.1) * n))
    if n_val < n_classes or n - n_val < n_classes or counts.min() < 2:
        return {**params, "early_stopping": False}
    return params


def _fit(model_name, params, seed, X, y):
    used = fit_params(model_name, params, y)
    if used is not params:
        print(f"[m4_adaptation] {model_name}: early_stopping off for n={len(y)} (split impossible)")
    model = build_model(model_name, used, seed)
    model.fit(X, y)
    return model


def adaptation_curve(
    model_name: str,
    params: dict,
    X_src: np.ndarray,
    y_src: np.ndarray,
    X_tgt: np.ndarray,
    y_tgt: np.ndarray,
    groups_tgt: np.ndarray,
    sizes: list[int],
    strategies: list[str] = STRATEGIES,
    n_repeats: int = 3,
    eval_fraction: float = 0.5,
    target_weight: int = 5,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics on the target evaluation part for every (repeat, size, strategy).

    Returns (metrics, per-spectrum predictions). Source-model fits are shared across
    sizes; `pooled` and `target_only` refit for every size. A size whose labelled set
    has a single class is skipped for the strategies that need labels.
    """
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise ValueError(f"Unknown strategies {sorted(unknown)}")
    rows, preds = [], []
    source = _fit(model_name, params, seed, X_src, y_src)
    mu_src = X_src.mean(axis=0)
    for rep in range(n_repeats):
        ev, pool = split_target(y_tgt, groups_tgt, eval_fraction, seed + rep)
        p_src_ev = source.predict_proba(X_tgt[ev])[:, 1]
        for k in sizes:
            lab = pool[: int(k)]
            have_both = len(np.unique(y_tgt[lab])) == 2
            for strat in strategies:
                if strat in LABEL_FREE and k != sizes[0]:
                    continue  # does not depend on k: report once
                if strat not in LABEL_FREE and not have_both:
                    continue
                if strat == "source_only":
                    prob = p_src_ev
                elif strat == "align_means":
                    shift = mu_src - X_tgt[pool].mean(axis=0)
                    prob = source.predict_proba(np.clip(X_tgt[ev] + shift, 0, None))[:, 1]
                elif strat == "recalibrate":
                    p_lab = source.predict_proba(X_tgt[lab])[:, 1]
                    prob = fit_apply("platt", y_tgt[lab], p_lab, p_src_ev)
                elif strat == "pooled":
                    Xa = np.vstack([X_src] + [X_tgt[lab]] * int(target_weight))
                    ya = np.concatenate([y_src] + [y_tgt[lab]] * int(target_weight))
                    prob = _fit(model_name, params, seed, Xa, ya).predict_proba(X_tgt[ev])[:, 1]
                else:  # target_only
                    m = _fit(model_name, params, seed, X_tgt[lab], y_tgt[lab])
                    prob = m.predict_proba(X_tgt[ev])[:, 1]
                n_lab = 0 if strat in LABEL_FREE else int(k)
                rows.append(
                    {
                        "model": model_name,
                        "repeat": rep,
                        "strategy": strat,
                        "n_target_labelled": n_lab,
                        "n_eval": len(ev),
                        "early_stopping_off": bool(
                            strat == "target_only"
                            and fit_params(model_name, params, y_tgt[lab]) is not params
                        ),
                        **evaluate(y_tgt[ev], prob),
                    }
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "model": model_name,
                            "repeat": rep,
                            "strategy": strat,
                            "n_target_labelled": n_lab,
                            "row": ev,
                            "y_true": y_tgt[ev],
                            "y_prob": prob,
                        }
                    )
                )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def summarise_curve(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over repeats per (model, strategy, size)."""
    keys = [c for c in ("species", "drug", "target", "model", "strategy", "n_target_labelled")]
    keys = [k for k in keys if k in metrics.columns]
    cols = ["auroc", "auprc", "sens_at_spec90", "ece", "brier"]
    out = metrics.groupby(keys)[cols].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def plot_curves(summary: pd.DataFrame, out_dir: Path, metric: str = "auroc") -> list[Path]:
    """One figure per (pair, target, model): metric vs number of labelled target spectra."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(
        zip(STRATEGIES, ["#9c9c9c", "#ee7fac", "#257de0", "#f47230", "#00b894"], strict=True)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (sp, dr, tg, model), d in summary.groupby(["species", "drug", "target", "model"]):
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        xmax = max(1, d["n_target_labelled"].max())
        for strat in STRATEGIES:
            s = d[d["strategy"] == strat].sort_values("n_target_labelled")
            if s.empty:
                continue
            mean, std = s[f"{metric}_mean"].to_numpy(), s[f"{metric}_std"].fillna(0).to_numpy()
            if strat in LABEL_FREE:  # flat reference lines
                ax.axhline(mean[0], color=colours[strat], ls="--", lw=1.5, label=strat)
                continue
            x = s["n_target_labelled"].to_numpy()
            ax.plot(x, mean, marker="o", ms=4, lw=2, color=colours[strat], label=strat)
            ax.fill_between(x, mean - std, mean + std, color=colours[strat], alpha=0.15, lw=0)
        ax.set(
            xlabel="Labelled target spectra used for adaptation",
            ylabel=metric.upper(),
            xlim=(0, xmax * 1.05),
            title=f"{sp} / {dr} -> {tg} ({model})",
        )
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = out_dir / f"adaptation_{sp.replace(' ', '_')}_{dr}_{tg}_{model}_{metric}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def _models(cfg: dict, pair: dict | None = None) -> dict[str, dict]:
    """Fixed parameters per model for one pair (no re-tuning; same for all strategies)."""
    return resolve_models(cfg["models"], pair)


def check_mode(cfg: dict, mode: str) -> None:
    """A config that declares its `mode` may only be run in that mode.

    Temporal and hospital adaptation use different fixed hyper-parameters (temporal ones
    must not come from holdout_train, which contains 2018 spectra), so each has its own
    config.
    """
    declared = cfg.get("mode")
    if declared is not None and declared != mode:
        raise ValueError(f"config '{cfg.get('name')}' is for --mode {declared}, not {mode}")


def _write(cfg, metrics, preds, results_dir, extra_info):
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "adaptation_metrics.csv", index=False, lineterminator="\n")
    preds.to_csv(out_dir / "adaptation_predictions.csv", index=False, lineterminator="\n")
    summary = summarise_curve(metrics)
    summary.to_csv(out_dir / "adaptation_summary.csv", index=False, lineterminator="\n")
    for metric in ("auroc", "auprc", "ece"):
        plot_curves(summary, out_dir / "figures", metric)
    info = {
        "config": cfg,
        "git_commit": _git_commit(),
        "package_versions": package_versions(),
        **extra_info,
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def _run_pair(cfg, pair, target, X_src, y_src, Xt, yt, gt, meta_frame):
    a = cfg["adaptation"]
    metrics, preds = [], []
    for model_name, params in _models(cfg, pair).items():
        m, p = adaptation_curve(
            model_name,
            params,
            X_src,
            y_src,
            Xt,
            yt,
            gt,
            [int(s) for s in a["sizes"]],
            a.get("strategies", list(STRATEGIES)),
            int(a.get("n_repeats", 3)),
            float(a.get("eval_fraction", 0.5)),
            int(a.get("target_weight", 5)),
            int(cfg["seed"]),
        )
        tag = {"species": pair["species"], "drug": pair["drug"], "target": target}
        metrics.append(m.assign(**tag))
        meta = meta_frame.iloc[p["row"].to_numpy()].reset_index(drop=True)
        preds.append(pd.concat([p.drop(columns="row").assign(**tag), meta], axis=1))
        print(f"[{cfg['name']}] {pair['species']} / {pair['drug']} -> {target} / {model_name}")
    return metrics, preds


def run_temporal_adaptation(
    cfg: dict,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """Development experiment: source 2015-2016 (temporal dev train pool), target 2017.

    Uses exactly the data of `generalisation.run_temporal_dev` (no test data).
    """
    from amr_maldi.generalisation import development_temporal_frame, temporal_dev_split

    check_mode(cfg, "temporal")
    cfg = apply_budget(cfg)
    t = cfg["temporal"]
    metrics, preds = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        df = development_temporal_frame(pair_dir)
        X = load_binned_spectra(df["code"], df["year"], cfg.get("site", "A"), cache_dir)
        y = df["label"].astype(int).to_numpy()
        groups = df["group"].astype(str).to_numpy()
        train, _, out_time = temporal_dev_split(
            df["year"].to_numpy(),
            y,
            groups,
            t["train_years"],
            t["val_year"],
            t.get("in_time_splits", 5),
            cfg["seed"],
        )
        train = subsample_train(train, groups, train_fraction(cfg), cfg["seed"])
        m, p = _run_pair(
            cfg,
            pair,
            str(t["val_year"]),
            X[train],
            y[train],
            X[out_time],
            y[out_time],
            groups[out_time],
            df.iloc[out_time][["code", "group", "year"]].reset_index(drop=True),
        )
        metrics += m
        preds += p
    info = {"partitions_used": "temporal_train restricted to holdout_train codes (no test)"}
    return _write(cfg, pd.concat(metrics, ignore_index=True), pd.concat(preds), results_dir, info)


def run_hospital_adaptation(
    cfg: dict,
    *,
    confirm: bool = False,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> pd.DataFrame:
    """FINAL (gated): source DRIAMS-A holdout_train, target each external site.

    B/C/D have no patient id, so every spectrum is its own group (spectrum-level split).
    """
    from amr_maldi.data import load_partition
    from amr_maldi.final_eval import _require, attach_labels, load_frozen_test

    _require(confirm)
    check_mode(cfg, "hospital")
    cfg = apply_budget(cfg)
    metrics, preds = [], []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        meta = json.loads((pair_dir / "external" / "metadata.json").read_text(encoding="utf-8"))
        train = load_partition(pair_dir, "holdout_train")
        groups = train["group"].astype(str).to_numpy()
        idx = subsample_train(np.arange(len(train)), groups, train_fraction(cfg), cfg["seed"])
        train = train.iloc[idx].reset_index(drop=True)
        X = load_binned_spectra(train["code"], train["year"], "A", cache_dir)
        y = train["label"].astype(int).to_numpy()
        for site, info in meta["sites"].items():
            if info.get("available") is False or site not in cfg.get("sites", [site]):
                continue
            test = attach_labels(
                load_frozen_test(pair_dir / "external" / f"{site}_test.csv", confirm=True),
                site,
                pair["species"],
                pair["drug"],
                confirm=True,
            )
            Xt = load_binned_spectra(test["code"], test["year"], site, cache_dir)
            yt = test["label"].astype(int).to_numpy()
            m, p = _run_pair(
                cfg,
                pair,
                site,
                X,
                y,
                Xt,
                yt,
                test["code"].astype(str).to_numpy(),
                test[["code", "year"]].reset_index(drop=True),
            )
            metrics += m
            preds += p
    info = {"partitions_used": "A holdout_train -> external test sites (FINAL, gated)"}
    return _write(cfg, pd.concat(metrics, ignore_index=True), pd.concat(preds), results_dir, info)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M4 adaptation curves (RQ-c)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("temporal", "hospital"), default="temporal")
    parser.add_argument(
        "--confirm-final-evaluation",
        action="store_true",
        help="required for --mode hospital (reads the frozen external test sets)",
    )
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    check_mode(cfg, args.mode)
    if args.mode == "temporal":
        summary = run_temporal_adaptation(cfg)
    else:
        summary = run_hospital_adaptation(cfg, confirm=args.confirm_final_evaluation)
    cols = ["species", "target", "model", "strategy", "n_target_labelled", "auroc_mean"]
    print(summary[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
