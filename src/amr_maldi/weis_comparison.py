"""Comparison table between our CV results and Weis et al. (2022).

Reads one or more `cv_summary.csv` files written by `amr_maldi.run` and the
reference numbers in `configs/weis2022_reference.yaml`, and returns one row per
(pair, model, metric) with both mean +- std values, the difference and a prevalence
column (AUPRC depends on prevalence, so AUPRC gaps must be read with it).

Methods that Weis et al. did not run (e.g. PIKE-GP, 1D-CNN) are kept with empty
reference columns so the table shows every method on the same rows.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

KEYS = ["species", "drug", "model"]


def load_reference(path: str | Path) -> tuple[pd.DataFrame, str]:
    """Return (long table species/drug/model/metric/ref_mean/ref_std, source string)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = []
    for entry in cfg["reference"]:
        for metric in cfg["metrics"]:
            if metric not in entry:
                continue
            mean, std = entry[metric]
            rows.append(
                {**{k: entry[k] for k in KEYS}, "metric": metric, "ref_mean": mean, "ref_std": std}
            )
    return pd.DataFrame(rows), cfg.get("source", "")


def load_summaries(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate cv_summary.csv files; a (pair, model) may appear only once."""
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    dup = df.duplicated(KEYS)
    if dup.any():
        raise ValueError(f"Duplicate (species, drug, model) rows: {df.loc[dup, KEYS].values}")
    return df


def comparison_table(
    summary: pd.DataFrame,
    reference: pd.DataFrame,
    metrics: Iterable[str] = ("auroc", "auprc"),
    prevalence: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Long table: ours vs Weis per (pair, model, metric).

    `summary` has columns species, drug, model, <metric>_mean, <metric>_std.
    `prevalence` (optional) has species, drug, prevalence.
    `within_1sd` is True when |ours - Weis| <= sqrt(std_ours^2 + std_ref^2).
    """
    rows = []
    for m in metrics:
        if f"{m}_mean" not in summary.columns:
            continue
        part = summary[KEYS + [f"{m}_mean", f"{m}_std"]].rename(
            columns={f"{m}_mean": "ours_mean", f"{m}_std": "ours_std"}
        )
        part["metric"] = m
        rows.append(part)
    ours = pd.concat(rows, ignore_index=True)
    out = ours.merge(reference, on=KEYS + ["metric"], how="outer")
    out["diff"] = out["ours_mean"] - out["ref_mean"]
    pooled = np.sqrt(out["ours_std"].fillna(0) ** 2 + out["ref_std"].fillna(0) ** 2)
    out["within_1sd"] = (out["diff"].abs() <= pooled).where(out["diff"].notna())
    if prevalence is not None:
        out = out.merge(
            prevalence[["species", "drug", "prevalence"]], on=["species", "drug"], how="left"
        )
    return out.sort_values(["species", "drug", "metric", "model"]).reset_index(drop=True)


def _fmt(mean: float, std: float) -> str:
    if pd.isna(mean):
        return "-"
    return f"{mean:.3f} +- {std:.3f}" if not pd.isna(std) else f"{mean:.3f}"


def to_markdown(table: pd.DataFrame, source: str = "") -> str:
    """Markdown table for the README / logbook / poster draft."""
    lines = [
        "| Pair | Model | Metric | Ours (CV) | Weis 2022 | Diff |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in table.iterrows():
        diff = "-" if pd.isna(r["diff"]) else f"{r['diff']:+.3f}"
        lines.append(
            f"| {r['species']} / {r['drug']} | {r['model']} | {r['metric'].upper()} | "
            f"{_fmt(r['ours_mean'], r['ours_std'])} | {_fmt(r['ref_mean'], r['ref_std'])} | "
            f"{diff} |"
        )
    if source:
        lines += ["", f"Reference: {source}."]
    return "\n".join(lines) + "\n"
