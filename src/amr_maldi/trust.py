"""M5 runner (RQ-d): calibration, recalibration and abstention from saved predictions.

Usage:
    python -m amr_maldi.trust --config configs/m5_trust.yaml

Reads per-spectrum predictions written by earlier runs (no model is trained here):
  - kind `cv`: results/<run>/cv_predictions.csv (out-of-fold, CV inside holdout_train).
    Within each outer fold the validation patients are split in two halves
    (patient-grouped); calibrators and abstention thresholds fitted on one half are
    applied to the other (cross-fitting). Mean +- std over the outer folds.
  - kind `temporal`: results/m4_temporal_dev/temporal_dev_predictions.csv.
    Calibrators and thresholds are fitted on the in-time hold-out (2015-2016 patients)
    and applied unchanged to the out-of-time year (2017): does calibration survive
    the shift in time? Patient-level bootstrap intervals.
No test partition is read.

Outputs in results/<name>/: calibration_metrics.csv, reliability_bins.csv,
abstention.csv, risk_coverage.csv and figures/*.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from amr_maldi.calibration import (
    calibration_slope_intercept,
    crossfit_calibrate,
    fit_apply,
    reliability_table,
)
from amr_maldi.data import REPO_ROOT
from amr_maldi.evaluation import bootstrap_metrics, summarize_bootstrap
from amr_maldi.metrics import evaluate
from amr_maldi.run import _git_commit, package_versions
from amr_maldi.selective import (
    apply_abstention,
    aurc,
    fit_abstention_thresholds,
    risk_coverage_curve,
)

KEYS = ["species", "drug", "model"]
# Fixed categorical order (colour follows the entity, never its rank).
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
COVERAGE_GRID = np.linspace(0.05, 1.0, 20)


def _metrics(y, p) -> dict:
    out = evaluate(y, p)
    out.update(calibration_slope_intercept(y, p))
    return out


def _policy_rows(y_fit, p_fit, y_app, p_app, g_app, policies, min_calls) -> list[dict]:
    rows = []
    for pol in policies:
        t_lo, t_hi = fit_abstention_thresholds(
            y_fit, p_fit, pol["max_false_susceptible"], pol["max_false_resistant"], min_calls
        )
        rows.append(
            {**pol, "t_lo": t_lo, "t_hi": t_hi, **apply_abstention(y_app, p_app, t_lo, t_hi, g_app)}
        )
    return rows


def _curve_on_grid(y, p) -> pd.DataFrame:
    """Risk at fixed coverage levels (so curves from different folds can be averaged)."""
    curve = risk_coverage_curve(y, p)
    idx = np.clip(np.ceil(COVERAGE_GRID * len(curve)).astype(int) - 1, 0, len(curve) - 1)
    return pd.DataFrame({"coverage": COVERAGE_GRID, "risk": curve["risk"].to_numpy()[idx]})


def _frames(out: dict[str, list]) -> dict[str, pd.DataFrame]:
    """Row dicts (metrics, abstention) and DataFrames (bins, curves) -> one frame each."""
    return {
        k: pd.concat(v, ignore_index=True)
        if v and isinstance(v[0], pd.DataFrame)
        else pd.DataFrame(v)
        for k, v in out.items()
    }


def analyse_cv(preds: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Cross-fitted recalibration and abstention inside each outer CV fold."""
    methods, seed = cfg["calibration"]["methods"], int(cfg["seed"])
    policies, min_calls = cfg["abstention"]["policies"], int(cfg["abstention"].get("min_calls", 10))
    out = {"metrics": [], "bins": [], "abstention": [], "curves": []}
    for key, d in preds.groupby(KEYS + ["source"], sort=False):
        meta = {**dict(zip(KEYS + ["source"], key, strict=True)), "eval_set": "cv"}
        pooled = {m: [] for m in methods}
        for fold, f in d.groupby("fold"):
            y, p, g = (
                f["y_true"].to_numpy(),
                f["y_prob"].to_numpy(),
                f["group"].astype(str).to_numpy(),
            )
            for m in methods:
                try:
                    q = crossfit_calibrate(
                        y, p, g, m, cfg["calibration"].get("crossfit_splits", 2), seed
                    )
                    pooled[m].append((y, q))
                    c = risk_coverage_curve(y, q)
                    out["metrics"].append(
                        {
                            **meta,
                            "fold": fold,
                            "method": m,
                            "n": len(y),
                            **_metrics(y, q),
                            "aurc": aurc(c),
                        }
                    )
                    out["curves"].append(_curve_on_grid(y, q).assign(**meta, fold=fold, method=m))
                    # abstention: thresholds fitted on half of the patients, applied to the rest
                    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
                    for half, (a, b) in enumerate(sgkf.split(np.zeros(len(y)), y, g)):
                        for r in _policy_rows(y[a], q[a], y[b], q[b], g[b], policies, min_calls):
                            out["abstention"].append(
                                {**meta, "fold": fold, "half": half, "method": m, **r}
                            )
                except ValueError as err:  # e.g. a calibration set with one class
                    out["metrics"].append({**meta, "fold": fold, "method": m, "skipped": str(err)})
                    continue
        for m in methods:
            if not pooled[m]:
                continue
            y = np.concatenate([a for a, _ in pooled[m]])
            q = np.concatenate([b for _, b in pooled[m]])
            out["bins"].append(
                reliability_table(y, q, cfg["calibration"].get("n_bins", 10)).assign(
                    **meta, method=m
                )
            )
    return _frames(out)


def analyse_temporal(preds: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Fit calibrators/thresholds on the in-time hold-out, apply to out-of-time."""
    methods, seed = cfg["calibration"]["methods"], int(cfg["seed"])
    policies, min_calls = cfg["abstention"]["policies"], int(cfg["abstention"].get("min_calls", 10))
    n_boot = int(cfg.get("n_boot", 1000))
    out = {"metrics": [], "bins": [], "abstention": [], "curves": []}
    for key, d in preds.groupby(KEYS + ["source"], sort=False):
        meta = dict(zip(KEYS + ["source"], key, strict=True))
        it, ot = d[d["eval_set"] == "in_time"], d[d["eval_set"] == "out_of_time"]
        yi, pi, gi = (
            it["y_true"].to_numpy(),
            it["y_prob"].to_numpy(),
            it["group"].astype(str).to_numpy(),
        )
        yo, po, go = (
            ot["y_true"].to_numpy(),
            ot["y_prob"].to_numpy(),
            ot["group"].astype(str).to_numpy(),
        )
        for m in methods:
            try:
                sets = {
                    # in-time: cross-fitted within the in-time patients (honest reference)
                    "in_time": (
                        yi,
                        crossfit_calibrate(
                            yi, pi, gi, m, cfg["calibration"].get("crossfit_splits", 2), seed
                        ),
                        gi,
                    ),
                    # out-of-time: calibrator fitted on ALL in-time patients, applied to 2017
                    "out_of_time": (yo, fit_apply(m, yi, pi, po), go),
                }
                for name, (y, q, g) in sets.items():
                    point = _metrics(y, q)
                    boot = bootstrap_metrics(y, q, g, n_boot, seed)
                    c = risk_coverage_curve(y, q)
                    out["metrics"].append(
                        {
                            **meta,
                            "eval_set": name,
                            "method": m,
                            "n": len(y),
                            **summarize_bootstrap(boot, {k: point[k] for k in boot.columns}),
                            "cal_slope": point["cal_slope"],
                            "cal_intercept": point["cal_intercept"],
                            "aurc": aurc(c),
                        }
                    )
                    out["bins"].append(
                        reliability_table(y, q, cfg["calibration"].get("n_bins", 10)).assign(
                            **meta, method=m, eval_set=name
                        )
                    )
                    out["curves"].append(
                        _curve_on_grid(y, q).assign(**meta, eval_set=name, method=m)
                    )
                # thresholds chosen on in-time patients (on the scale of the calibrator
                # fitted on them) and applied unchanged to the out-of-time year
                q_fit = fit_apply(m, yi, pi, pi)
                for r in _policy_rows(
                    yi, q_fit, yo, sets["out_of_time"][1], go, policies, min_calls
                ):
                    out["abstention"].append({**meta, "eval_set": "out_of_time", "method": m, **r})
            except ValueError as err:  # e.g. a calibration set with one class
                out["metrics"].append({**meta, "method": m, "skipped": str(err)})
                continue
    return _frames(out)


def _save_figures(bins: pd.DataFrame, curves: pd.DataFrame, fig_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for (sp, dr, src, ev), d in bins.groupby(["species", "drug", "source", "eval_set"]):
        models = list(dict.fromkeys(d["model"]))
        methods = list(dict.fromkeys(d["method"]))
        fig, axes = plt.subplots(
            1, len(models), figsize=(3.2 * len(models), 3.4), squeeze=False, sharey=True
        )
        for ax, model in zip(axes[0], models, strict=True):
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9c9c9c")
            for i, m in enumerate(methods):
                b = d[(d["model"] == model) & (d["method"] == m)]
                ax.plot(
                    b["mean_pred"],
                    b["frac_pos"],
                    marker="o",
                    ms=4,
                    lw=2,
                    color=COLOURS[i % 6],
                    label=m,
                )
            ax.set(title=model, xlabel="Predicted P(resistant)", xlim=(0, 1), ylim=(0, 1))
            ax.grid(alpha=0.2)
        axes[0, 0].set_ylabel("Observed fraction resistant")
        axes[0, -1].legend(title="Recalibration", fontsize=7, title_fontsize=7, frameon=False)
        fig.suptitle(f"Reliability: {sp} / {dr} ({src}, {ev})", fontsize=10)
        fig.tight_layout()
        p = fig_dir / f"reliability_{sp.replace(' ', '_')}_{dr}_{src}_{ev}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    mean_curves = (
        curves[curves["method"] == "none"]
        .groupby(["species", "drug", "source", "eval_set", "model", "coverage"], as_index=False)[
            "risk"
        ]
        .mean()
    )
    for (sp, dr, src, ev), d in mean_curves.groupby(["species", "drug", "source", "eval_set"]):
        fig, ax = plt.subplots(figsize=(4.5, 3.4))
        for i, (model, c) in enumerate(d.groupby("model", sort=False)):
            ax.plot(c["coverage"], c["risk"], lw=2, color=COLOURS[i % 6], label=model)
        ax.set(
            xlabel="Coverage (fraction of isolates with an early call)",
            ylabel="Error among calls",
            xlim=(0, 1),
            title=f"{sp} / {dr} ({src}, {ev})",
        )
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        p = fig_dir / f"risk_coverage_{sp.replace(' ', '_')}_{dr}_{src}_{ev}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def run_trust(
    cfg: dict, results_dir: str | Path = REPO_ROOT / "results"
) -> dict[str, pd.DataFrame]:
    """Run M5 on every prediction source in the config; write CSVs and figures."""
    results_dir = Path(results_dir)
    out_dir = results_dir / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[pd.DataFrame]] = {}
    for src in cfg["sources"]:
        path = Path(src["path"])
        preds = pd.read_csv(path if path.is_absolute() else results_dir.parent / path)
        if (
            "eval_set" in preds.columns
            and preds["eval_set"].astype(str).str.contains("test|external|2018").any()
        ):
            raise PermissionError("M5 development analysis must not read final test predictions")
        preds["source"] = src["name"]
        res = analyse_cv(preds, cfg) if src["kind"] == "cv" else analyse_temporal(preds, cfg)
        for k, v in res.items():
            parts.setdefault(k, []).append(v)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}
    for k, fname in (
        ("metrics", "calibration_metrics"),
        ("bins", "reliability_bins"),
        ("abstention", "abstention"),
        ("curves", "risk_coverage"),
    ):
        tables[k].to_csv(out_dir / f"{fname}.csv", index=False, lineterminator="\n")
    _save_figures(tables["bins"], tables["curves"], out_dir / "figures")
    info = {"config": cfg, "git_commit": _git_commit(), "package_versions": package_versions()}
    (out_dir / "run_info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="M5 calibration and abstention")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tables = run_trust(cfg)
    m = tables["metrics"]
    cols = [
        c
        for c in ["species", "model", "source", "eval_set", "method", "ece", "brier", "auroc"]
        if c in m.columns
    ]
    print(
        m[cols]
        .groupby([c for c in cols if c not in ("ece", "brier", "auroc")], dropna=False)
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
