"""Mark the main m/z regions of the M6 importance maps (Task 4).

    python scripts/mark_importance_regions.py \
        --importance results/m6_interpret_mac/importance.csv --out results/m6_interpret_mac

Writes `main_regions.csv` (top-k bins of each method merged into regions, with real vs
permuted-label importance, fold signal-to-noise and consensus between LR-L1 and
LightGBM-SHAP) and `figures/importance_regions_{pair}.png`. Development data only
(importance from the CV folds inside holdout_train).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from amr_maldi.importance_regions import main_regions  # noqa: E402

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#333333"
METHOD_LABEL = {"lr_l1": "L1 logistic regression", "lightgbm_shap": "LightGBM mean |SHAP|"}


def figure(imp: pd.DataFrame, regions: pd.DataFrame, out: Path, peak_mz: float, n_label: int):
    for (sp, dr), d in imp.groupby(["species", "drug"]):
        methods = [m for m in ("lr_l1", "lightgbm_shap") if m in set(d["method"])]
        fig, axes = plt.subplots(len(methods), 1, figsize=(9, 2.6 * len(methods)), sharex=True)
        axes = [axes] if len(methods) == 1 else axes
        for ax, m in zip(axes, methods, strict=True):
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
                    alpha=0.25 if cons else 0.18,
                    hatch="///" if cons else None,
                    lw=0,
                )
            ymax = d.loc[d["method"] == m, "importance_mean"].max()
            for _, row in r.head(n_label).iterrows():
                star = "*" if row["consensus_other_method"] else ""
                ax.annotate(
                    f"{row['peak_mz']:.0f}{star}",
                    (row["peak_mz"], row["importance_real"] / row["n_top_bins"]),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=INK,
                )
            ax.axvline(peak_mz, color=INK, ls=":", lw=0.8)
            ax.text(peak_mz, ymax * 1.05, f" m/z {peak_mz:.0f}", fontsize=6, color=INK, va="top")
            ax.set_ylabel(f"{METHOD_LABEL.get(m, m)}\n(normalised)", fontsize=8)
            ax.set_ylim(0, ymax * 1.15)
            ax.grid(alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].legend(fontsize=7, frameon=False, loc="upper right")
        axes[-1].set_xlabel("m/z (Da)")
        fig.suptitle(
            f"{sp} / {dr}: main importance regions (top-k bins merged; "
            "* and hatched = found by both methods; mean over 5 CV folds)",
            fontsize=9,
        )
        fig.tight_layout()
        fig.savefig(out / f"importance_regions_{sp.replace(' ', '_')}_{dr}.png", dpi=150)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--importance", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=20, help="top bins per method")
    p.add_argument("--tolerance", type=int, default=2, help="bins merged into one region")
    p.add_argument("--peak-mz", type=float, default=2415.0)
    p.add_argument("--n-label", type=int, default=6, help="regions labelled per panel")
    args = p.parse_args(argv)
    imp = pd.read_csv(args.importance)
    regions = main_regions(imp, args.k, args.tolerance)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    regions.to_csv(out / "main_regions.csv", index=False, lineterminator="\n")
    figure(imp, regions, out / "figures", args.peak_mz, args.n_label)
    cols = ["species", "method", "region_rank", "peak_mz", "importance_real"]
    cols += ["ratio_real_vs_permuted", "consensus_other_method"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(regions[regions["region_rank"] <= 5][cols].round(3))


if __name__ == "__main__":
    main()
