"""External-site (DRIAMS-B/C/D) test partitions for the cross-hospital study (RQ-c, M4).

These partitions are a frozen EXTERNAL TEST SET: they are never used for training,
tuning, normalisation or bin selection. Only the final evaluation script may load
their labels (re-derived from the site's clean.csv with the same label rules as A).

DRIAMS-B/C/D ship only `{year}_clean.csv` (no `_strat.csv`), so there is no
patient_no: spectra cannot be grouped by patient. Uncertainty for external results
is therefore estimated with a spectrum-level bootstrap, which may underestimate the
variance if one patient contributes several spectra.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.labels import apply_labels
from amr_maldi.splits import hospital_split

EXTERNAL_SITES = ("B", "C", "D")
EXTERNAL_YEAR = 2018
LOW_POWER_MIN_POSITIVES = 30
# Proxy labels where a site has no result for the project drug (team decision, logbook
# Session 19). Methicillin resistance in S. aureus is detected with the cefoxitin screen
# test (EUCAST recommends cefoxitin as the surrogate for oxacillin), and DRIAMS-D reports no
# oxacillin. Columns are tried in order: the first valid label of a spectrum is used.
PROXY_LABELS: dict[tuple[str, str, str], tuple[str, ...]] = {
    ("Staphylococcus aureus", "Oxacillin", "D"): ("Cefoxitin_screen", "Cefoxitin"),
}
# A proxy cell is evaluated only with at least this many resistant AND susceptible spectra;
# otherwise it is recorded as not available. Fixed before counting (logbook Session 21).
PROXY_MIN_PER_CLASS = 30
GROUP_NOTE = (
    "No patient_no in DRIAMS-B/C/D (no *_strat.csv); spectra cannot be grouped by patient. "
    "External uncertainty is reported with a spectrum-level bootstrap, which may "
    "underestimate variance when a patient contributes several spectra."
)


def label_columns(species: str, drug: str, site: str) -> tuple[str, ...]:
    """AST columns that define the label of a pair at a site (the drug, or its proxy)."""
    return PROXY_LABELS.get((species, drug, site), (drug,))


def site_labels(table: pd.DataFrame, species: str, columns: Iterable[str]) -> pd.Series:
    """Label per row from the first column (in order) that gives a valid label."""
    out = pd.Series(np.nan, index=table.index, dtype=float)
    for col in columns:
        if col in table.columns:
            lab = apply_labels(table, "species", col, species).astype(float)
            out = out.fillna(pd.Series(lab.to_numpy(), index=table.index))
    return out


def proxy_sufficient(summary: dict) -> bool:
    return (
        summary["n_resistant"] >= PROXY_MIN_PER_CLASS
        and summary["n_susceptible"] >= PROXY_MIN_PER_CLASS
    )


def labelled_site_spectra(
    clean: pd.DataFrame,
    binned_codes: Iterable[str],
    species: str,
    drug: str,
    columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Rows of a site's clean.csv for one pair that have a binned spectrum and a valid label.

    Same rules as DRIAMS-A: exact species match (MIX! rows excluded), R=1, S=0, I->1,
    '-'/NaN/mixed discarded, intrinsic resistance excluded. `columns` (default: the drug)
    are the AST columns tried in order (proxy labels). Returns columns code, label.
    """
    columns = tuple(columns) if columns is not None else (drug,)
    binned = {str(c) for c in binned_codes}
    sub = clean[(clean["species"] == species) & clean["code"].astype(str).isin(binned)].copy()
    if not any(c in sub.columns for c in columns):
        return pd.DataFrame({"code": pd.Series(dtype=str), "label": pd.Series(dtype=float)})
    sub["label"] = site_labels(sub, species, columns).to_numpy()
    sub = sub.dropna(subset=["label"])
    if sub["code"].duplicated().any():
        raise ValueError(f"Duplicate spectrum codes for {species}/{drug}")
    return pd.DataFrame({"code": sub["code"].astype(str).to_numpy(), "label": sub["label"]})


def external_test_codes(
    train_codes: Iterable[str], site_codes: Iterable[str], site: str
) -> np.ndarray:
    """External test codes for a site via `splits.hospital_split` (train = DRIAMS-A).

    Raises if any code appears both in the A training data and at the external site.
    """
    train_codes = [str(c) for c in train_codes]
    site_codes = [str(c) for c in site_codes]
    overlap = set(train_codes) & set(site_codes)
    if overlap:
        raise ValueError(f"{len(overlap)} spectrum codes shared between A and site {site}")
    sites = np.array(["A"] * len(train_codes) + [site] * len(site_codes))
    _, test_idx = hospital_split(sites, None, source_site="A", target_site=site)
    return np.asarray(train_codes + site_codes)[test_idx]


def label_summary(labels: np.ndarray | pd.Series) -> dict:
    """Counts of R/S and a low-power flag (fewer than LOW_POWER_MIN_POSITIVES resistant)."""
    y = np.asarray(labels, dtype=float)
    n_r, n_s = int((y == 1).sum()), int((y == 0).sum())
    return {
        "n_spectra": n_r + n_s,
        "n_resistant": n_r,
        "n_susceptible": n_s,
        "prevalence": n_r / (n_r + n_s) if n_r + n_s else float("nan"),
        "low_power": n_r < LOW_POWER_MIN_POSITIVES,
    }


def save_external_split(
    out_dir: str | Path, site: str, codes: np.ndarray, summary: dict, run_meta: dict
) -> dict:
    """Write {site}_test.csv (code, site, year; NO labels) and update external/metadata.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{site}_test.csv"
    pd.DataFrame({"code": codes, "site": site, "year": EXTERNAL_YEAR}).to_csv(
        csv_path, index=False, lineterminator="\n"
    )
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    meta_path = out / "metadata.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {**run_meta, "group_def": GROUP_NOTE, "sites": {}, "sha256": {}}
    )
    meta["generated_date"] = str(date.today())
    meta["sites"][site] = summary
    meta["sha256"][csv_path.name] = sha
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta


def record_unavailable(out_dir: str | Path, site: str, reason: str, run_meta: dict) -> dict:
    """Record in external/metadata.json that a pair cannot be evaluated at a site."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "metadata.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {**run_meta, "group_def": GROUP_NOTE, "sites": {}, "sha256": {}}
    )
    meta["generated_date"] = str(date.today())
    meta["sites"][site] = {"available": False, "reason": reason}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta
