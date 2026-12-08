"""Mark the main m/z regions of the M6 importance maps (Task 4).

    python scripts/mark_importance_regions.py \
        --importance results/m6_interpret_mac/importance.csv --out results/m6_interpret_mac

Writes `main_regions.csv` (top-k bins of each method merged into regions, with real vs
permuted-label importance, fold signal-to-noise and consensus between LR-L1 and
LightGBM-SHAP) and `figures/importance_regions_{pair}.png`. Development data only
(importance from the CV folds inside holdout_train).

With `--workstation-check` (needs MLSALUD_DATA_DIR), each region also gets univariate
AUROCs on holdout_train: resistant vs susceptible on all spectra and on clinical spectra
only (workstation != HospitalHygiene), and HospitalHygiene vs other spectra. A region
that separates HospitalHygiene but not R/S among clinical spectra points to a screening
shortcut rather than a resistance marker.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from amr_maldi.data import SPLITS_DIR, load_binned_spectra, load_partition, pair_dirname  # noqa: E402
from amr_maldi.importance_regions import main_regions, region_auroc  # noqa: E402
from amr_maldi.paths import strat_csv  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#333333"
METHOD_LABEL = {"lr_l1": "L1 logistic regression", "lightgbm_shap": "LightGBM mean |SHAP|"}


def _label_positions(mz: list[float], y: list[float], ymax: float, min_gap: float = 700.0):
    """Stagger labels of nearby regions vertically so they do not overlap."""
    order = sorted(range(len(mz)), key=lambda i: mz[i])
    clusters: list[list[int]] = []
    for i in order:  # consecutive labels closer than min_gap share one cluster
        if clusters and mz[i] - mz[clusters[-1][-1]] < min_gap:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    pos = [0.0] * len(mz)
    for c in clusters:
        base = max(y[i] for i in c)
        for level, i in enumerate(sorted(c, key=lambda i: -y[i])):
            pos[i] = base + ymax * (0.04 + 0.1 * level)
    return pos


def figure(
    imp: pd.DataFrame, regions: pd.DataFrame, out: Path, peak_mz: float, n_label: int, k: int
):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    for (sp, dr), d in imp.groupby(["species", "drug"]):
        methods = [m for m in ("lr_l1", "lightgbm_shap") if m in set(d["method"])]
        fig, axes = plt.subplots(len(methods), 1, figsize=(9, 2.9 * len(methods)), sharex=True)
        axes = [axes] if len(methods) == 1 else axes
        for ax, m in zip(axes, methods, strict=True):
            real = d[(d["method"] == m) & (~d["permuted_labels"])].set_index("bin")
            for permuted, colour, label in ((True, GREY, "permuted labels"), (False, BLUE, "real")):
                s = d[(d["method"] == m) & (d["permuted_labels"] == permuted)]
                ax.plot(s["mz"], s["importance_mean"], lw=1, color=colour, label=label)
            r = regions[(regions["species"] == sp) & (regions["method"] == m)]
            for _, row in r.iterrows():
                cons = bool(row["consensus_other_method"])
                ax.axvspan(
                    row["mz_start"] - 15,
                    row["mz_end"] + 15,
                    color=ORANGE if cons else GREY,
                    alpha=0.3 if cons else 0.2,
                    hatch="///" if cons else None,
                    lw=0,
                )
            ymax = float(real["importance_mean"].max())
            top = r.head(n_label)
            ys = [float(real.loc[b, "importance_mean"]) for b in top["peak_bin"]]
            pos = _label_positions(top["peak_mz"].tolist(), ys, ymax)
            for (_, row), yl in zip(top.iterrows(), pos, strict=True):
                star = "*" if row["consensus_other_method"] else ""
                reading = str(row.get("region_reading", ""))
                tag = (
                    " (HH)"
                    if reading.startswith("tracks")
                    else (" (mixed)" if reading.startswith("mixed") else "")
                )
                ax.text(
                    row["peak_mz"] + 60,
                    yl,
                    f"{row['peak_mz']:.0f}{star}{tag}",
                    fontsize=7,
                    color=INK,
                    va="bottom",
                )
            ax.axvline(peak_mz, color=INK, ls=":", lw=0.8)
            ax.set_ylabel(f"{METHOD_LABEL.get(m, m)}\n(normalised)", fontsize=8)
            ax.set_ylim(0, ymax * 1.45)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        handles += [
            Patch(
                facecolor=ORANGE, alpha=0.3, hatch="///", label="region found by both methods (*)"
            ),
            Patch(facecolor=GREY, alpha=0.2, label="region found by this method only"),
            Line2D([0], [0], color=INK, ls=":", lw=0.8, label=f"m/z {peak_mz:.0f} (PSM-mec check)"),
        ]
        axes[0].legend(handles=handles, fontsize=7, frameon=False, loc="upper right")
        axes[-1].set_xlabel("m/z (Da)")
        fig.suptitle(
            f"{sp} / {dr}: main importance regions (top-{k} bins merged, mean over 5 CV folds)\n"
            "(HH) = separates HospitalHygiene (screening) spectra, not R/S among clinical spectra; "
            "(mixed) = both",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(out / f"importance_regions_{sp.replace(' ', '_')}_{dr}.png", dpi=150)
        plt.close(fig)


def workstation_check(regions: pd.DataFrame) -> pd.DataFrame:
    """Add univariate R/S and HospitalHygiene AUROCs per region (holdout_train only)."""
    out = []
    for (sp, dr), r in regions.groupby(["species", "drug"], sort=False):
        train = load_partition(SPLITS_DIR / pair_dirname(sp, dr), "holdout_train")
        ws = pd.concat(
            [
                pd.read_csv(strat_csv(int(y)), usecols=["code", "workstation"], low_memory=False)
                for y in sorted(train["year"].unique())
            ]
        ).drop_duplicates("code")
        # only the holdout_train codes are looked up; all other strat rows are discarded
        w = train["code"].map(ws.set_index("code")["workstation"])
        if w.isna().any():
            raise ValueError(f"{int(w.isna().sum())} codes without workstation")
        X = load_binned_spectra(train["code"], train["year"])
        y = train["label"].astype(int).to_numpy()
        hh = (w == "HospitalHygiene").to_numpy()
        r = r.copy()
        spans = list(zip(r["bin_start"], r["bin_end"], strict=True))
        r["auroc_resistance_all"] = [region_auroc(X, y, s, e) for s, e in spans]
        r["auroc_resistance_clinical"] = [region_auroc(X[~hh], y[~hh], s, e) for s, e in spans]
        r["auroc_hospital_hygiene"] = [region_auroc(X, hh, s, e) for s, e in spans]
        # Descriptive heuristic (thresholds chosen by hand, not tuned). In-sample: the AUROCs
        # use the same holdout_train spectra that selected the regions (optimistic).
        # With hh = |AUROC_HH - 0.5| and clin = |AUROC_R/S among clinical spectra - 0.5|:
        #   "tracks screening (HospitalHygiene)": hh >= 0.2 and clin < 0.05
        #   "mixed (screening and clinical R/S)": hh >= 0.2 and clin >= 0.05
        #   "R/S signal in clinical spectra":     hh < 0.2 and clin >= 0.05
        #   "unclear": otherwise
        hh_sep = (r["auroc_hospital_hygiene"] - 0.5).abs()
        clin = (r["auroc_resistance_clinical"] - 0.5).abs()
        r["region_reading"] = [
            (
                "mixed (screening and clinical R/S)"
                if b >= 0.05
                else "tracks screening (HospitalHygiene)"
            )
            if a >= 0.2
            else ("R/S signal in clinical spectra" if b >= 0.05 else "unclear")
            for a, b in zip(hh_sep, clin, strict=True)
        ]
        out.append(r)
    return pd.concat(out).sort_index()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--importance", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=20, help="top bins per method")
    p.add_argument("--tolerance", type=int, default=2, help="bins merged into one region")
    p.add_argument("--peak-mz", type=float, default=2415.0)
    p.add_argument("--n-label", type=int, default=6, help="regions labelled per panel")
    p.add_argument("--workstation-check", action="store_true")
    args = p.parse_args(argv)
    imp = pd.read_csv(args.importance)
    regions = main_regions(imp, args.k, args.tolerance)
    if args.workstation_check:
        regions = workstation_check(regions)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    regions.to_csv(out / "main_regions.csv", index=False, lineterminator="\n")
    figure(imp, regions, out / "figures", args.peak_mz, args.n_label, args.k)
    cols = ["species", "method", "region_rank", "peak_mz", "importance_real"]
    cols += ["ratio_real_vs_permuted", "consensus_other_method"]
    cols += [c for c in regions.columns if c.startswith("auroc_")]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(regions[regions["region_rank"] <= 5][cols].round(3))


if __name__ == "__main__":
    main()
