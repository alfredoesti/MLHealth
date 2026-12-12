"""Draw every figure of the A0 poster from the saved results (no DRIAMS data needed).

Usage (from the repository root):
    python scripts/make_poster_figures.py [--out results/poster]

Inputs (all committed):
    results/baseline_tuned/cv_summary.csv, results/m3_tuned/cv_summary.csv   practice (CV) scores
    results/m4_final/final_temporal.csv, final_external.csv                   2018 and B/C/D exams
    results/m4_final/final_{temporal,external}_abstention.csv                 early answers
    results/m4_adaptation_hospital/adaptation_summary.csv                     local cases
    results/weis_protocol/summary.csv, results/weis_protocol_no_hygiene/summary.csv
    configs/weis2022_reference.yaml                                           published values
    results/m6_interpret_mac/main_regions.csv, stability.csv                  interpretability

Outputs (PDF), named after the poster panel that uses them:
    fig_p1_clinical_pipeline.pdf      panel 1 (diagram, no data)
    fig_p3_test_design.pdf            panel 3 (diagram, no data)
    fig_p5_screening.pdf              panel 5
    fig_p6_hospitals.pdf              panel 6, RQ (c)
    fig_p6_local_cases.pdf            panel 6, RQ (c)
    fig_p7_early_answers.pdf          panel 7, RQ (d)
    fig_p8_regions.pdf                panel 8
    fig_p8_validation.pdf             panel 8

Panel 2 tables: spectra and resistant counts per pair come from `python scripts/label_counts.py`
(needs DRIAMS); spectra per external site are the row counts of data/splits/*/external/*_test.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results"
CM = 1 / 2.54
NAVY, BLUE, ORANGE, GREEN = "#000E78", "#2A78D6", "#EB6834", "#1BAF7A"
GREY, LIGHTGREY, DARK = "#8A8A86", "#C9C8C2", "#1A1A19"
PAIRS = [
    ("Staphylococcus aureus", "MRSA"),
    ("Escherichia coli", "E. coli"),
    ("Klebsiella pneumoniae", "K. pneumoniae"),
]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 19,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#52514E",
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
}


def _box(ax, x, y, w, h, text, fc, fs, pad=0.05, lw=1.5, bold=False):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad}", fc=fc, ec="#333333", lw=lw)
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=DARK,
    )


def _arrow(ax, x0, y0, x1, y1, lw=2, scale=20):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", lw=lw, color="#333333", mutation_scale=scale),
    )


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / name)


# ------------------------------------------------------------------ panel 1
def fig_clinical_pipeline(out: Path) -> None:
    fs = 17
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(-0.15, 12.15)
    ax.set_ylim(-0.15, 6.5)
    ax.axis("off")
    ax.text(0, 6.1, "Today", fontsize=fs + 3, weight="bold")
    y, h = 4.3, 1.2
    _box(ax, 0, y, 2.4, h, "Sample from\nthe patient", "#eeeeee", fs)
    _arrow(ax, 2.5, y + h / 2, 2.95, y + h / 2)
    _box(ax, 3.0, y, 2.4, h, "Bacteria\ngrown in\nthe lab", "#eeeeee", fs)
    _arrow(ax, 5.5, y + h / 2, 5.95, y + h / 2)
    _box(ax, 6.0, y, 2.5, h, "MALDI-TOF:\nwhich\nbacteria?", "#dbe6ff", fs)
    _arrow(ax, 8.6, y + h / 2, 9.15, y + h / 2)
    _box(ax, 9.2, y, 2.8, h, "Antibiotic test:\nwhich drugs\nwork?", "#eeeeee", fs)
    ax.text(
        7.25, y + h + 0.25, "in minutes", ha="center", fontsize=fs + 2, color=NAVY, weight="bold"
    )
    ax.text(
        10.6,
        y + h + 0.25,
        "1 to 3 days later",
        ha="center",
        fontsize=fs + 2,
        color="#bb0000",
        weight="bold",
    )
    ax.text(0, 3.2, "Our study", fontsize=fs + 3, weight="bold")
    _arrow(ax, 7.25, y - 0.1, 7.25, 2.65)
    _box(ax, 6.0, 1.4, 2.5, 1.2, "Same\nspectrum\n→ our model", "#dbe6ff", fs)
    _box(ax, 9.2, 2.45, 2.8, 0.95, "Probably resistant:\nchange drug", "#fbd6d6", fs)
    _box(ax, 9.2, 1.35, 2.8, 0.7, "Probably works", "#d6f0d6", fs)
    _box(ax, 9.2, 0.0, 2.8, 0.95, "Not sure:\nwait for the lab", "#f3f3f3", fs)
    for yy in (2.9, 1.7, 0.5):
        _arrow(ax, 8.6, 2.0, 9.15, yy)
    _save(fig, out, "fig_p1_clinical_pipeline.pdf")


# ------------------------------------------------------------------ panel 3
def fig_test_design(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(26 * CM, 15 * CM))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(
        0,
        5.9,
        "Exam 1: a later year, same hospital",
        fontsize=21,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    _box(ax, 0.0, 4.0, 5.6, 1.2, "Learn: hospital A, 2015-2017", "#DCE8F8", 19, pad=0.02, lw=2)
    _box(ax, 6.8, 4.0, 3.2, 1.2, "Exam: A, 2018", "#FBE3D6", 19, pad=0.02, lw=2)
    _arrow(ax, 5.65, 4.6, 6.75, 4.6, lw=3, scale=30)
    ax.text(
        0, 3.25, "Exam 2: other hospitals", fontsize=21, fontweight="bold", color=NAVY, va="top"
    )
    _box(ax, 0.0, 1.35, 5.6, 1.2, "Learn: hospital A (Basel)", "#DCE8F8", 19, pad=0.02, lw=2)
    for i, site in enumerate("BCD"):
        _box(ax, 6.8 + i * 1.1, 1.35, 0.95, 1.2, site, "#FBE3D6", 19, pad=0.02, lw=2, bold=True)
    _arrow(ax, 5.65, 1.95, 6.75, 1.95, lw=3, scale=30)
    ax.text(
        0,
        0.75,
        "The same patient is never on both sides.\n"
        "Exam answers were looked at only once, at the end.",
        fontsize=18,
        color=DARK,
        va="top",
    )
    _save(fig, out, "fig_p3_test_design.pdf")


# ------------------------------------------------------------------ panel 5
def fig_screening(out: Path) -> None:
    def lgbm(path: Path) -> pd.Series:
        t = pd.read_csv(path)
        return t[t.model == "lightgbm"].set_index("species").auroc_mean

    allp = lgbm(RES / "weis_protocol" / "summary.csv")
    noh = lgbm(RES / "weis_protocol_no_hygiene" / "summary.csv")
    ref = yaml.safe_load((REPO / "configs" / "weis2022_reference.yaml").read_text())
    weis = {r["species"]: r["auroc"][0] for r in ref["reference"] if r["model"] == "lightgbm"}
    fig, ax = plt.subplots(figsize=(26 * CM, 10 * CM))
    w = 0.26
    for i, (sp, _) in enumerate(PAIRS):
        for k, (v, c) in enumerate(
            zip([allp[sp], noh[sp], weis[sp]], [BLUE, "#9DBEEA", LIGHTGREY], strict=True)
        ):
            ax.bar(i + (k - 1) * w, v, w * 0.95, color=c)
            ax.text(i + (k - 1) * w, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=15)
    ax.set_xticks(range(3))
    ax.set_xticklabels([p[1] for p in PAIRS], fontsize=19)
    for t in ax.get_xticklabels()[1:]:
        t.set_style("italic")
    ax.set_ylim(0.5, 0.95)
    ax.set_ylabel("AUROC (LightGBM)", fontsize=18)
    ax.grid(axis="y", color="#E7E6E1")
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Patch(color=BLUE, label="ours, all samples*"),
            Patch(color="#9DBEEA", label="ours, without screening swabs*"),
            Patch(color=LIGHTGREY, label="Weis et al. 2022**"),
        ],
        frameon=False,
        fontsize=16,
        loc="lower left",
        ncol=2,
        bbox_to_anchor=(0, -0.42),
    )
    fig.text(
        0.0,
        -0.52,
        "* scored the published way (10 random 80/20 splits).  "
        "** reference values, only partly checked against the article.",
        fontsize=13,
        color="#52514E",
        transform=ax.transAxes,
    )
    _save(fig, out, "fig_p5_screening.pdf")


# ------------------------------------------------------------------ panel 6
def fig_hospitals(out: Path) -> None:
    cv = pd.read_csv(RES / "baseline_tuned" / "cv_summary.csv")
    cv = cv[cv.model == "lightgbm"].set_index("species")
    final = pd.concat(
        [
            pd.read_csv(RES / "m4_final" / "final_temporal.csv"),
            pd.read_csv(RES / "m4_final" / "final_external.csv"),
        ]
    )
    final = final[final.model == "lightgbm"]
    sets = ["A_temporal_2018", "external_B", "external_C", "external_D"]
    colours = {"MRSA": NAVY, "E. coli": GREEN, "K. pneumoniae": "#C2570C"}
    fig, ax = plt.subplots(figsize=(26 * CM, 13 * CM))
    ax.axvspan(-0.5, 1.5, color="#EEF2FB", zorder=0)
    ax.text(0.5, 0.985, "same hospital", ha="center", va="top", fontsize=19, color=NAVY)
    ax.text(3.0, 0.985, "other hospitals", ha="center", va="top", fontsize=19, color=DARK)
    for k, (sp, name) in enumerate(PAIRS):
        off = (k - 1) * 0.17
        m, s = cv.loc[sp, "auroc_mean"], cv.loc[sp, "auroc_std"]
        rows = [(m, m - s, m + s, False)]  # practice: CV mean +- sd
        for es in sets:  # exams: bootstrap 95% interval
            r = final[(final.species == sp) & (final.eval_set == es)]
            if r.empty:
                rows.append(None)
                continue
            r = r.iloc[0]
            low = bool(r.get("low_power")) if pd.notna(r.get("low_power")) else False
            rows.append((r.auroc, r.auroc_lo, r.auroc_hi, low))
        xs = [j + off for j, r in enumerate(rows) if r]
        ax.plot(xs, [r[0] for r in rows if r], "-", color=colours[name], lw=2.5, alpha=0.6)
        for j, r in enumerate(rows):
            if r is None:
                continue
            v, lo, hi, low = r
            ax.errorbar(
                j + off,
                v,
                yerr=[[v - lo], [hi - v]],
                fmt="o",
                ms=14,
                color=colours[name],
                mfc="white" if low else colours[name],
                mew=3,
                elinewidth=2.5,
                capsize=6,
                label=name if j == 0 else None,
            )
    ax.axhline(0.5, ls="--", color=GREY, lw=2)
    ax.text(4.45, 0.505, "coin flip", ha="right", va="bottom", fontsize=17, color=GREY)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["A\n(practice)", "A\n2018", "B", "C", "D"], fontsize=19)
    ax.set_xlabel("Hospital where the model is tested", fontsize=19)
    ax.set_ylabel("AUROC (1 = perfect)", fontsize=19)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0.35, 1.0)
    ax.grid(axis="y", color="#E7E6E1")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=18, loc="lower left", ncol=3, bbox_to_anchor=(0, -0.5))
    _save(fig, out, "fig_p6_hospitals.pdf")


def fig_local_cases(out: Path) -> None:
    """Mean over the five models: trained at A only vs pooled with the largest local set."""
    a = pd.read_csv(RES / "m4_adaptation_hospital" / "adaptation_summary.csv")
    before = a[a.strategy == "source_only"].groupby(["species", "target"]).auroc_mean.mean()
    pooled = a[a.strategy == "pooled"]
    pooled = pooled[pooled.n_target_labelled == pooled.n_target_labelled.max()]
    after = pooled.groupby(["species", "target"]).auroc_mean.mean()
    cv = pd.concat(
        [
            pd.read_csv(RES / "baseline_tuned" / "cv_summary.csv"),
            pd.read_csv(RES / "m3_tuned" / "cv_summary.csv"),
        ]
    )
    home = cv.groupby("species").auroc_mean.mean()  # level at hospital A, five models
    short = {"MRSA": "MRSA", "E. coli": "E. coli", "K. pneumoniae": "K. pn."}
    fig, ax = plt.subplots(figsize=(26 * CM, 12 * CM))
    w, x, ticks, labels = 0.38, 0.0, [], []
    for sp, name in PAIRS:
        sites = sorted(before.loc[sp].index)
        x0 = x
        for site in sites:
            ax.bar(x - w / 2, before[(sp, site)], w, color=LIGHTGREY)
            ax.bar(x + w / 2, after[(sp, site)], w, color=GREEN)
            ticks.append(x)
            labels.append(site)
            x += 1.15
        ax.plot([x0 - 0.5, x - 0.65], [home[sp]] * 2, ls="--", color=NAVY, lw=2.5)
        ax.text(
            (x0 + x - 1.15) / 2,
            0.985,
            short[name],
            ha="center",
            va="top",
            fontsize=19,
            style="normal" if name == "MRSA" else "italic",
        )
        x += 0.6
    ax.axhline(0.5, ls=":", color=GREY, lw=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=19)
    ax.set_xlabel("New hospital", fontsize=19)
    ax.set_ylabel("AUROC", fontsize=19)
    ax.set_ylim(0.35, 1.0)
    ax.set_xlim(-0.6, x - 0.75)
    ax.grid(axis="y", color="#E7E6E1")
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Patch(color=LIGHTGREY, label="trained at A only"),
            Patch(color=GREEN, label="+ up to 200 local cases"),
            plt.Line2D([], [], ls="--", color=NAVY, lw=2.5, label="level at hospital A"),
        ],
        loc="lower left",
        ncol=2,
        frameon=False,
        fontsize=18,
        bbox_to_anchor=(0, -0.45),
    )
    _save(fig, out, "fig_p6_local_cases.pdf")


# ------------------------------------------------------------------ panel 7
def fig_early_answers(out: Path) -> None:
    """Median coverage over pairs, models and sites at each pre-registered error limit."""

    def cov(path: Path) -> pd.Series:
        t = pd.read_csv(path)
        return t.groupby(["max_false_susceptible", "max_false_resistant"]).coverage.median() * 100

    home = cov(RES / "m4_final" / "final_temporal_abstention.csv")
    other = cov(RES / "m4_final" / "final_external_abstention.csv")
    limits = list(home.index)
    names = ["strict", "medium", "loose"]
    fig, ax = plt.subplots(figsize=(26 * CM, 12 * CM))
    x = np.arange(len(limits))
    ax.bar(x - 0.2, home.values, 0.38, color=BLUE, label="Basel 2018")
    ax.bar(x + 0.2, other.values, 0.38, color=ORANGE, label="Other hospitals")
    for i in x:
        ax.text(i - 0.2, home.values[i] + 1.5, f"{home.values[i]:.0f}%", ha="center", fontsize=17)
        ax.text(i + 0.2, other.values[i] + 1.5, f"{other.values[i]:.0f}%", ha="center", fontsize=17)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"{n}\n({fs * 100:.0f}% / {fr * 100:.0f}%)"
            for n, (fs, fr) in zip(names, limits, strict=True)
        ],
        fontsize=17,
    )
    ax.set_xlabel("Error limit (wrong 'susceptible' / wrong 'resistant')", fontsize=17)
    ax.set_ylabel("Isolates with an early answer", fontsize=17)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=17, loc="upper left")
    ax.grid(axis="y", color="#E7E6E1")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, out, "fig_p7_early_answers.pdf")


# ------------------------------------------------------------------ panel 8


def fig_regions(out: Path) -> None:
    """Share of the main regions of each analysis by what they track (region_reading)."""
    d = pd.read_csv(RES / "m6_interpret_mac" / "main_regions.csv")
    group = {
        "R/S signal in clinical spectra": "resistance",
        "tracks screening (HospitalHygiene)": "screening",
        "mixed (screening and clinical R/S)": "unclear",
        "unclear": "unclear",
    }
    d["what"] = d.region_reading.map(group)
    parts = [
        ("resistance", NAVY, "separates resistant from susceptible in patient samples"),
        ("screening", "#E8731A", "recognises screening swabs"),
        ("unclear", "#C9C8C2", "unclear"),
    ]
    methods = [("lightgbm_shap", "SHAP"), ("lr_l1", "L1")]
    rows = [(sp, lab, m, ml) for sp, lab in PAIRS for m, ml in methods]
    fig, ax = plt.subplots(figsize=(24 * CM, 12 * CM))
    for y, (sp, _lab, m, _ml) in enumerate(rows):
        s = d[(d.species == sp) & (d.method == m)]
        share = s.what.value_counts(normalize=True) * 100
        left = 0.0
        for key, colour, _ in parts:
            v = share.get(key, 0.0)
            ax.barh(y, v, left=left, color=colour, height=0.75)
            if v >= 8:
                txt_col = "white" if key != "unclear" else DARK
                ax.text(
                    left + v / 2,
                    y,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=18,
                    color=txt_col,
                )
            left += v
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lab}, {ml}" for _, lab, _, ml in rows], fontsize=18)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the main regions (%)", fontsize=18)
    ax.tick_params(axis="x", labelsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[Patch(color=c, label=lab) for _, c, lab in parts],
        frameon=False,
        fontsize=17,
        loc="upper left",
        ncol=1,
        bbox_to_anchor=(-0.32, -0.2),
    )
    _save(fig, out, "fig_p8_regions.pdf")


def fig_validation(out: Path) -> None:
    """Top-50 overlap: mean over the three pairs (bar) and range over pairs (whisker).

    'Same method' and 'shuffled labels' average the two methods within each pair."""
    st = pd.read_csv(RES / "m6_interpret_mac" / "stability.csv")
    g = st.groupby(["species", "comparison", "method"]).topk_overlap.mean() * 100
    cats = [
        ("Same method,\nnew data", [("fold_vs_fold", "lightgbm_shap"), ("fold_vs_fold", "lr_l1")]),
        ("The two methods\nagree", [("lr_vs_lightgbm", "both")]),
        (
            "Random labels\n(control)",
            [("real_vs_permuted", "lightgbm_shap"), ("real_vs_permuted", "lr_l1")],
        ),
    ]
    fig, ax = plt.subplots(figsize=(30 * CM, 9 * CM))
    for i, (_, keys) in enumerate(cats):
        vals = [sum(g[(sp,) + k] for k in keys) / len(keys) for sp, _ in PAIRS]
        m, lo, hi = np.mean(vals), min(vals), max(vals)
        ax.bar(i, m, 0.6, color=[NAVY, "#5B7BD5", "#C9C8C2"][i])
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color=DARK, capsize=8, lw=2)
        ax.text(i + 0.33, m, f"{lo:.0f}-{hi:.0f}%", va="center", fontsize=17, weight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[0] for c in cats], fontsize=16)
    ax.set_ylabel("Shared top-50 regions (%)", fontsize=15)
    ax.set_ylim(0, 90)
    ax.set_xlim(-0.5, 2.9)
    ax.grid(axis="y", color="#E7E6E1")
    ax.set_axisbelow(True)
    _save(fig, out, "fig_p8_validation.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(RES / "poster"), help="output folder")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for f in (
            fig_clinical_pipeline,
            fig_test_design,
            fig_screening,
            fig_hospitals,
            fig_local_cases,
            fig_early_answers,
            fig_regions,
            fig_validation,
        ):
            f(out)


if __name__ == "__main__":
    main()
