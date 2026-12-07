"""M6 runner: interpretability analyses from a YAML config (development data only).

Usage:
    python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml
    # optional, gated (reads external test SPECTRA, never their labels):
    python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml \
        --site-shortcut --confirm-final-evaluation

Per pair and stored CV fold (inside holdout_train): L1-LR and LightGBM are fitted on
the training fold with real and with patient-permuted labels; importances are
computed (LR coefficients; LightGBM mean |TreeSHAP| on the validation fold); every
model in `models` is scored on validation spectra shifted along m/z. The year
shortcut uses the M4 temporal development frame (2015-2017). Outputs go to
results/<name>/ (CSVs + figures/).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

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
from amr_maldi.fixed_params import resolve_models
from amr_maldi.interpret import (
    PSM_MEC_MZ,
    bin_to_mz,
    explanation_stability,
    importance_rank,
    l1_logreg_params,
    lightgbm_shap,
    lr_coefficients,
    mz_to_bin,
    peak_report,
    permute_labels_by_group,
    shift_robustness,
    shortcut_auroc,
    topk_overlap,
)
from amr_maldi.metrics import evaluate
from amr_maldi.models import build_model
from amr_maldi.run import _git_commit, fold_indices, package_versions

IMPORTANCE_METHODS = ("lr_l1", "lightgbm_shap")
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def _fit(name, params, seed, X, y):
    model = build_model(name, params, seed)
    model.fit(X, y)
    return model


def _models(cfg: dict, pair: dict | None = None) -> dict[str, dict]:
    return resolve_models(cfg.get("models"), pair)


def pair_config(cfg: dict, pair: dict) -> dict:
    """Config for one pair: if `importance.lightgbm` is not given, the explained LightGBM
    uses the same fixed parameters as the `lightgbm` entry of `models` for this pair."""
    imp = dict(cfg["importance"])
    if "lightgbm" not in imp:
        imp["lightgbm"] = _models(cfg, pair).get("lightgbm", {})
    return {**cfg, "importance": imp}


def fold_importances(cfg, X, y, groups, tr, va, seed) -> tuple[dict, list[dict]]:
    """Importance vectors (real and permuted labels) and validation AUROCs for one fold."""
    imp_cfg = cfg["importance"]
    lr_params = l1_logreg_params(imp_cfg.get("lr_l1_C", 0.05))
    lgb_params = dict(imp_cfg.get("lightgbm", {}))
    n_shap = int(imp_cfg.get("shap_max_samples", 300))
    rng = np.random.default_rng(seed)
    va_shap = va if len(va) <= n_shap else np.sort(rng.choice(va, n_shap, replace=False))
    vectors, rows = {}, []
    for permuted in (False, True):
        yt = permute_labels_by_group(y[tr], groups[tr], seed) if permuted else y[tr]
        lr = _fit("logreg", lr_params, seed, X[tr], yt)
        lgb = _fit("lightgbm", lgb_params, seed, X[tr], yt)
        vectors[("lr_l1", permuted)] = lr_coefficients(lr)
        vectors[("lightgbm_shap", permuted)] = np.abs(lightgbm_shap(lgb, X[va_shap])).mean(0)
        for method, model in (("lr_l1", lr), ("lightgbm_shap", lgb)):
            auc = evaluate(y[va], model.predict_proba(X[va])[:, 1])["auroc"]
            rows.append({"method": method, "permuted_labels": permuted, "val_auroc": auc})
        if not permuted:
            vectors["_lgb_model"] = lgb
            vectors["_va_shap"] = va_shap
    return vectors, rows


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation of |importance|; NaN if one map is constant (e.g. all-zero L1)."""
    a, b = np.abs(a), np.abs(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def _normalise(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return a / a.sum() if a.sum() > 0 else a


def analyse_pair(cfg: dict, pair: dict, splits_dir, cache_dir) -> dict[str, pd.DataFrame]:
    cfg = pair_config(cfg, pair)
    seed = int(cfg["seed"])
    k, tol = (
        int(cfg["importance"].get("top_k", 50)),
        int(cfg["importance"].get("tolerance_bins", 2)),
    )
    shifts = [int(s) for s in cfg.get("shifts", [-3, -2, -1, 0, 1, 2, 3])]
    pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
    train = load_partition(pair_dir, "holdout_train")
    folds = fold_indices(train["code"], load_cv_folds(pair_dir))
    X = load_binned_spectra(train["code"], train["year"], cfg.get("site", "A"), cache_dir)
    y = train["label"].astype(int).to_numpy()
    groups = train["group"].astype(str).to_numpy()
    tag = {"species": pair["species"], "drug": pair["drug"]}
    vec: dict = {}
    sanity, shift_rows, expl_rows, peak_rows = [], [], [], []
    for i, (tr, va) in enumerate(folds):
        tr = subsample_train(tr, groups, train_fraction(cfg), seed + i)
        v, rows = fold_importances(cfg, X, y, groups, tr, va, seed + i)
        sanity += [{**tag, "fold": i, **r} for r in rows]
        for key, val in v.items():
            if not str(key[0]).startswith("_"):
                vec[(*key, i)] = val
        lgb, va_shap = v["_lgb_model"], v["_va_shap"]
        expl_rows += [
            {**tag, "fold": i, **r}
            for r in explanation_stability(lgb, X[va_shap], shifts).to_dict("records")
        ]
        for name, params in _models(cfg, pair).items():
            model = _fit(name, params, seed, X[tr], y[tr])
            shift_rows += [
                {**tag, "fold": i, "model": name, **r}
                for r in shift_robustness(model, X[va], y[va], shifts).to_dict("records")
            ]
        print(f"[{cfg['name']}] {pair['species']} / {pair['drug']}: fold {i} done")
    n_folds = len(folds)
    # ---- importance summary (normalised |importance|, mean +- std over folds)
    imp_rows = []
    for method in IMPORTANCE_METHODS:
        for permuted in (False, True):
            M = np.vstack([_normalise(vec[(method, permuted, i)]) for i in range(n_folds)])
            mean = M.mean(0)
            order = np.argsort(-mean, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(1, len(order) + 1)
            imp_rows.append(
                pd.DataFrame(
                    {
                        **tag,
                        "method": method,
                        "permuted_labels": permuted,
                        "bin": np.arange(len(mean)),
                        "mz": bin_to_mz(np.arange(len(mean))),
                        "importance_mean": mean,
                        "importance_std": M.std(0, ddof=1) if n_folds > 1 else 0.0,
                        "rank": rank,
                    }
                )
            )
    # ---- agreement: across folds, across methods, real vs permuted
    stab = []
    for method in IMPORTANCE_METHODS:
        for a, b in combinations(range(n_folds), 2):
            stab.append(
                {
                    **tag,
                    "comparison": "fold_vs_fold",
                    "method": method,
                    "a": a,
                    "b": b,
                    "topk_overlap": topk_overlap(
                        vec[(method, False, a)], vec[(method, False, b)], k, tol
                    ),
                }
            )
        for i in range(n_folds):
            real, perm = vec[(method, False, i)], vec[(method, True, i)]
            stab.append(
                {
                    **tag,
                    "comparison": "real_vs_permuted",
                    "method": method,
                    "a": i,
                    "b": i,
                    "topk_overlap": topk_overlap(real, perm, k, tol),
                    "spearman": _spearman(real, perm),
                }
            )
    for i in range(n_folds):
        a, b = vec[("lr_l1", False, i)], vec[("lightgbm_shap", False, i)]
        stab.append(
            {
                **tag,
                "comparison": "lr_vs_lightgbm",
                "method": "both",
                "a": i,
                "b": i,
                "topk_overlap": topk_overlap(a, b, k, tol),
                "spearman": _spearman(a, b),
            }
        )
    # ---- known peak (all pairs: S. aureus is the positive case, the others a control)
    peak = cfg.get("peak", {})
    mz, ptol = float(peak.get("mz", PSM_MEC_MZ)), int(peak.get("tolerance_bins", 1))
    b0 = mz_to_bin(mz)
    bins = np.arange(b0 - ptol, b0 + ptol + 1)
    rep = peak_report(X, y, mz, ptol)
    for method in IMPORTANCE_METHODS:
        for i in range(n_folds):
            peak_rows.append(
                {
                    **tag,
                    **rep,
                    "method": method,
                    "fold": i,
                    "best_rank": importance_rank(vec[(method, False, i)], bins),
                    "best_rank_permuted": importance_rank(vec[(method, True, i)], bins),
                    "n_bins": X.shape[1],
                }
            )
    return {
        "importance": pd.concat(imp_rows, ignore_index=True),
        "stability": pd.DataFrame(stab),
        "sanity": pd.DataFrame(sanity),
        "peak": pd.DataFrame(peak_rows),
        "shift": pd.DataFrame(shift_rows),
        "explanation_stability": pd.DataFrame(expl_rows),
    }


def _probes(cfg: dict) -> dict[str, dict]:
    """Shortcut probes. A weak linear probe can miss a shortcut that a tree model finds,
    so the default uses both and the conclusion should follow the strongest."""
    default = {"lightgbm": {"n_estimators": 100}, "logreg": {"C": 0.01, "max_iter": 2000}}
    return dict(cfg.get("shortcut", {}).get("probes", default))


def year_shortcut(cfg: dict, pair: dict, splits_dir, cache_dir) -> list[dict]:
    """Can the acquisition year be predicted from the spectrum? (development data)"""
    from amr_maldi.generalisation import development_temporal_frame

    sc = cfg.get("shortcut", {})
    pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
    df = development_temporal_frame(pair_dir)
    X = load_binned_spectra(df["code"], df["year"], cfg.get("site", "A"), cache_dir)
    prev = json.dumps(df.groupby("year")["label"].mean().round(3).to_dict())
    return [
        {
            "species": pair["species"],
            "drug": pair["drug"],
            "target": "year",
            "probe": name,
            **shortcut_auroc(
                X,
                df["year"].to_numpy(),
                df["group"].astype(str).to_numpy(),
                name,
                params,
                int(sc.get("n_splits", 5)),
                int(cfg["seed"]),
            ),
            "prevalence_by_year": prev,
        }
        for name, params in _probes(cfg).items()
    ]


def site_shortcut(
    cfg: dict, *, confirm: bool = False, splits_dir=SPLITS_DIR, cache_dir=DEFAULT_CACHE_DIR
) -> pd.DataFrame:
    """GATED: A vs each external site from the spectrum alone (labels are not read).

    Reads external test spectra, so it requires confirm=True (team go-ahead)."""
    from amr_maldi.final_eval import _require, load_frozen_test

    _require(confirm)
    sc = cfg.get("shortcut", {})
    n_max = int(sc.get("site_max_per_class", 500))
    rows = []
    for pair in cfg["pairs"]:
        pair_dir = Path(splits_dir) / pair_dirname(pair["species"], pair["drug"])
        meta = json.loads((pair_dir / "external" / "metadata.json").read_text(encoding="utf-8"))
        a = load_partition(pair_dir, "holdout_train")
        rng = np.random.default_rng(int(cfg["seed"]))
        a = a.iloc[np.sort(rng.permutation(len(a))[:n_max])]
        Xa = load_binned_spectra(a["code"], a["year"], "A", cache_dir)
        for site, info in meta["sites"].items():
            if info.get("available") is False:
                continue
            t = load_frozen_test(pair_dir / "external" / f"{site}_test.csv", confirm=True)
            t = t.iloc[np.sort(rng.permutation(len(t))[:n_max])]
            Xt = load_binned_spectra(t["code"], t["year"], site, cache_dir)
            X = np.vstack([Xa, Xt])
            target = np.array(["A"] * len(Xa) + [site] * len(Xt))
            groups = np.concatenate([a["group"].astype(str), t["code"].astype(str)])
            for name, params in _probes(cfg).items():
                res = shortcut_auroc(
                    X, target, groups, name, params, int(sc.get("n_splits", 5)), int(cfg["seed"])
                )
                rows.append(
                    {
                        "species": pair["species"],
                        "drug": pair["drug"],
                        "target": f"site_A_vs_{site}",
                        "probe": name,
                        **res,
                    }
                )
    return pd.DataFrame(rows)


def _figures(tables: dict[str, pd.DataFrame], out_dir: Path, peak_mz: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    imp = tables["importance"]
    for (sp, dr), d in imp.groupby(["species", "drug"]):
        fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True)
        for ax, method in zip(axes, IMPORTANCE_METHODS, strict=True):
            for permuted, colour, label in (
                (True, "#9c9c9c", "permuted labels"),
                (False, COLOURS[0], "real labels"),
            ):
                s = d[(d["method"] == method) & (d["permuted_labels"] == permuted)]
                ax.plot(s["mz"], s["importance_mean"], lw=1, color=colour, label=label)
            ax.axvline(peak_mz, color=COLOURS[1], ls="--", lw=1, label=f"m/z {peak_mz:.0f}")
            ax.set_ylabel(f"{method}\n(normalised)", fontsize=8)
            ax.grid(alpha=0.2)
        axes[0].legend(fontsize=7, frameon=False)
        axes[1].set_xlabel("m/z (Da)")
        fig.suptitle(f"Global importance over m/z: {sp} / {dr} (mean over CV folds)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"importance_{sp.replace(' ', '_')}_{dr}.png", dpi=150)
        plt.close(fig)
    sh = (
        tables["shift"]
        .groupby(["species", "drug", "model", "shift_da"], as_index=False)["auroc"]
        .agg(["mean", "std"])
    )
    for (sp, dr), d in sh.groupby(["species", "drug"]):
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        for i, (model, s) in enumerate(d.groupby("model", sort=False)):
            ax.errorbar(
                s["shift_da"],
                s["mean"],
                yerr=s["std"].fillna(0),
                marker="o",
                ms=4,
                lw=2,
                capsize=2,
                color=COLOURS[i % 6],
                label=model,
            )
        ax.set(
            xlabel="m/z shift applied to validation spectra (Da)",
            ylabel="AUROC",
            title=f"Robustness to m/z shifts: {sp} / {dr}",
        )
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / f"shift_robustness_{sp.replace(' ', '_')}_{dr}.png", dpi=150)
        plt.close(fig)


def run_interpret(
    cfg: dict,
    splits_dir: str | Path = SPLITS_DIR,
    results_dir: str | Path = REPO_ROOT / "results",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> dict[str, pd.DataFrame]:
    cfg = apply_budget(cfg)
    out_dir = Path(results_dir) / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[pd.DataFrame]] = {}
    shortcuts = []
    for pair in cfg["pairs"]:
        for k, v in analyse_pair(cfg, pair, splits_dir, cache_dir).items():
            parts.setdefault(k, []).append(v)
        if cfg.get("shortcut", {}).get("year", True):
            shortcuts += year_shortcut(cfg, pair, splits_dir, cache_dir)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    tables["shortcut"] = pd.DataFrame(shortcuts)
    for k, df in tables.items():
        df.to_csv(out_dir / f"{k}.csv", index=False, lineterminator="\n")
    _figures(tables, out_dir / "figures", float(cfg.get("peak", {}).get("mz", PSM_MEC_MZ)))
    info = {
        "config": cfg,
        "git_commit": _git_commit(),
        "package_versions": package_versions(),
        "partitions_used": "CV folds in holdout_train; temporal dev frame (year shortcut)",
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M6 interpretability analyses")
    parser.add_argument("--config", required=True)
    parser.add_argument("--site-shortcut", action="store_true", help="A vs B/C/D (gated)")
    parser.add_argument("--confirm-final-evaluation", action="store_true")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.site_shortcut:
        df = site_shortcut(cfg, confirm=args.confirm_final_evaluation)
        out = REPO_ROOT / "results" / cfg["name"]
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "site_shortcut.csv", index=False, lineterminator="\n")
        print(df.to_string(index=False))
        return
    tables = run_interpret(cfg)
    print(
        tables["sanity"]
        .groupby(["species", "method", "permuted_labels"])["val_auroc"]
        .mean()
        .round(3)
        .to_string()
    )
    print(
        tables["peak"]
        .groupby(["species", "method"])[["auroc_univariate", "best_rank"]]
        .median()
        .to_string()
    )
    print(tables["shortcut"].to_string(index=False))


if __name__ == "__main__":
    main()
