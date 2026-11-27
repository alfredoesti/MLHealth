"""Data directory helpers. All paths are resolved from MLSALUD_DATA_DIR."""

from __future__ import annotations

import os
from pathlib import Path


def get_data_dir() -> Path:
    """Return the root data directory from MLSALUD_DATA_DIR env var.

    Raises EnvironmentError if the variable is not set.
    """
    val = os.environ.get("MLSALUD_DATA_DIR")
    if not val:
        raise EnvironmentError(
            "MLSALUD_DATA_DIR is not set. "
            "Point it to the root of the DRIAMS download, e.g.:\n"
            "  $env:MLSALUD_DATA_DIR = 'D:\\DRIAMS'  (PowerShell)\n"
            "  export MLSALUD_DATA_DIR=/data/DRIAMS   (bash)"
        )
    return Path(val)


def site_dir(site: str = "A", *, validate: bool = False) -> Path:
    """Return the DRIAMS-{site} directory."""
    p = get_data_dir() / f"DRIAMS-{site}"
    if validate and not p.is_dir():
        raise FileNotFoundError(f"Site directory not found: {p}")
    return p


def year_dir(
    year: int | str, site: str = "A", dtype: str = "id", *, validate: bool = False
) -> Path:
    """Return {site_dir}/{dtype}/{year}."""
    p = site_dir(site) / dtype / str(year)
    if validate and not p.is_dir():
        raise FileNotFoundError(f"Year directory not found: {p}")
    return p


def strat_csv(year: int | str, site: str = "A", *, validate: bool = False) -> Path:
    """Return path to {year}_strat.csv (has patient_no, acquisition_date, etc.)."""
    p = year_dir(year, site, "id") / f"{year}_strat.csv"
    if validate and not p.is_file():
        raise FileNotFoundError(f"Strat CSV not found: {p}")
    return p


def clean_csv(year: int | str, site: str = "A", *, validate: bool = False) -> Path:
    """Return path to {year}_clean.csv (no patient info)."""
    p = year_dir(year, site, "id") / f"{year}_clean.csv"
    if validate and not p.is_file():
        raise FileNotFoundError(f"Clean CSV not found: {p}")
    return p


def binned_csv(year: int | str, site: str = "A", *, validate: bool = False) -> Path:
    """Return path to {year}_binned_6000.csv."""
    p = year_dir(year, site, "binned_6000") / f"{year}_binned_6000.csv"
    if validate and not p.is_file():
        raise FileNotFoundError(f"Binned CSV not found: {p}")
    return p
