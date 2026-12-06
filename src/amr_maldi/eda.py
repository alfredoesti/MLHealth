"""EDA helper functions for DRIAMS data exploration."""

from __future__ import annotations

import numpy as np
import pandas as pd

from amr_maldi.labels import label_counts


def spectrum_counts_per_year(dfs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Return DataFrame with index=year, columns=[total_spectra, unique_patients]."""
    rows = {}
    for year, df in sorted(dfs.items()):
        n_spectra = len(df)
        n_patients = df["patient_no"].dropna().nunique() if "patient_no" in df.columns else 0
        rows[year] = {"total_spectra": n_spectra, "unique_patients": n_patients}
    return pd.DataFrame.from_dict(rows, orient="index")


def spectra_per_patient_stats(df: pd.DataFrame) -> dict[str, float]:
    """Return mean, median, max, p95 of spectra-per-patient distribution."""
    if "patient_no" not in df.columns:
        return {"mean": 0.0, "median": 0.0, "max": 0.0, "p95": 0.0}
    counts = df["patient_no"].dropna().value_counts()
    return {
        "mean": float(counts.mean()),
        "median": float(counts.median()),
        "max": float(counts.max()),
        "p95": float(np.percentile(counts.values, 95)),
    }


def prevalence_by_year(dfs: dict[int, pd.DataFrame], species: str, drug: str) -> pd.DataFrame:
    """Return DataFrame with index=year, columns=[n_R, n_S, n_I, n_tested, prevalence_R].

    Filters to exact species match (no MIX! prefix).
    """
    rows = {}
    for year, df in sorted(dfs.items()):
        sub = df[df["species"] == species] if "species" in df.columns else df
        c = label_counts(sub, drug)
        n_tested = c["R"] + c["S"] + c["I"]
        prevalence = c["R"] / n_tested if n_tested > 0 else float("nan")
        rows[year] = {
            "n_R": c["R"],
            "n_S": c["S"],
            "n_I": c["I"],
            "n_tested": n_tested,
            "prevalence_R": prevalence,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def workstation_counts(dfs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Return counts per workstation per year as a wide DataFrame.

    Rows are workstations, columns are years.
    """
    all_counts: dict[int, pd.Series] = {}
    for year, df in sorted(dfs.items()):
        if "workstation" in df.columns:
            all_counts[year] = df["workstation"].value_counts()
        else:
            all_counts[year] = pd.Series(dtype=int)
    result = pd.DataFrame(all_counts).fillna(0).astype(int)
    result.index.name = "workstation"
    return result


def preprocessed_without_antibiogram(preprocessed_count: int, labelled_count: int) -> dict:
    """Return fraction of preprocessed spectra without any antibiogram label.

    Args:
        preprocessed_count: total spectra in the preprocessed folder.
        labelled_count: spectra that have at least one non-null, non-'-' antibiotic label.
    """
    without = preprocessed_count - labelled_count
    fraction = without / preprocessed_count if preprocessed_count > 0 else float("nan")
    return {
        "preprocessed_total": preprocessed_count,
        "labelled": labelled_count,
        "without_antibiogram": without,
        "fraction_without": fraction,
    }
