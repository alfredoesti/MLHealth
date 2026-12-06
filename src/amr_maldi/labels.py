"""Label parsing and standardisation for DRIAMS AST data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Species-drug combinations with intrinsic (expected) resistance, excluded from modelling.
# Source: EUCAST Expected Resistant Phenotypes v1.2 (2023), tables for Enterobacterales
# and Staphylococcus aureus. Drug names follow the DRIAMS-A id-table column names; an
# entry whose column does not exist simply never matches.
# Fix (2026-12): the previous list had E. coli / ampicillin, which is NOT intrinsic
# (E. coli is usually ampicillin-susceptible); K. pneumoniae is the intrinsically
# ampicillin-resistant one (chromosomal SHV-1 penicillinase).
# None of the three project pairs (S. aureus-oxacillin, E. coli-ceftriaxone,
# K. pneumoniae-ceftriaxone) is affected.
_ENTEROBACTERALES_EXPECTED_R = (
    "Penicillin",
    "Vancomycin",
    "Teicoplanin",
    "Fusidic acid",
    "Clindamycin",
    "Daptomycin",
    "Linezolid",
)
INTRINSIC_RESISTANCE: frozenset[tuple[str, str]] = frozenset(
    {
        ("Klebsiella pneumoniae", "Ampicillin-Amoxicillin"),
        ("Klebsiella pneumoniae", "Ampicillin"),
        ("Klebsiella pneumoniae", "Amoxicillin"),
        ("Klebsiella pneumoniae", "Ticarcillin"),
        ("Staphylococcus aureus", "Aztreonam"),
        ("Staphylococcus aureus", "Colistin"),
        *(
            (sp, d)
            for sp in ("Escherichia coli", "Klebsiella pneumoniae")
            for d in _ENTEROBACTERALES_EXPECTED_R
        ),
    }
)

# Detects mixed results like 'R(1), S(1)' or 'I(1), S(1)'
_MIX_RE = re.compile(r"[RIS]\(\d+\)")


def parse_label(raw: str | float | None, *, drop_intermediate: bool = False) -> int | None:
    """Parse a single raw AST label to 0, 1, or None.

    Rules (D1):
      - 'R'            → 1
      - 'S'            → 0
      - 'I'            → 1  (merged with R per EUCAST 2019+ convention)
      - 'I' with drop_intermediate=True → None
      - '-'            → None (not tested)
      - NaN / None     → None
      - mixed 'R(1), S(1)' style → None (ambiguous, discarded)
      - any other value → None
    """
    if raw is None:
        return None
    if isinstance(raw, float) and np.isnan(raw):
        return None
    s = str(raw).strip()
    if s == "-" or s == "nan":
        return None
    if _MIX_RE.search(s):
        return None
    if s == "R":
        return 1
    if s == "S":
        return 0
    if s == "I":
        return None if drop_intermediate else 1
    return None


def apply_labels(
    df: pd.DataFrame,
    species_col: str,
    drug: str,
    species: str,
    *,
    drop_intermediate: bool = False,
    exclude_intrinsic: bool = True,
) -> pd.Series:
    """Return a Float32 Series of 0.0/1.0/NaN aligned with df.index.

    NaN means 'exclude this row' (not tested, ambiguous, or intrinsic resistance).
    """
    if exclude_intrinsic and (species, drug) in INTRINSIC_RESISTANCE:
        return pd.Series(np.nan, index=df.index, dtype="Float32")

    raw = df[drug] if drug in df.columns else pd.Series(np.nan, index=df.index)
    parsed = raw.map(lambda x: parse_label(x, drop_intermediate=drop_intermediate))
    # pd.NA (nullable int) or None both mean missing; convert carefully
    return pd.Series(
        [float(v) if (v is not None and not pd.isna(v)) else np.nan for v in parsed],
        index=df.index,
        dtype="Float32",
    )


def label_counts(df: pd.DataFrame, drug: str) -> dict[str, int]:
    """Count R, S, I, not_tested, mixed, and total for a drug column in df."""
    if drug not in df.columns:
        return {"R": 0, "S": 0, "I": 0, "not_tested": 0, "mixed": 0, "total": len(df)}
    raw = df[drug]
    # Convert to string only for non-null values; treat NaN separately
    is_nan = raw.isna()
    col = raw.fillna("").astype(str).str.strip()
    return {
        "R": int((col == "R").sum()),
        "S": int((col == "S").sum()),
        "I": int((col == "I").sum()),
        "not_tested": int((col == "-").sum()) + int(is_nan.sum()),
        "mixed": int(col.map(lambda x: bool(_MIX_RE.search(x)) if x else False).sum()),
        "total": len(df),
    }
