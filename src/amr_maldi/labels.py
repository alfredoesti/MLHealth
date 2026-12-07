"""Label parsing and standardisation for DRIAMS AST data."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Species-drug combinations with intrinsic (expected) resistance, excluded from modelling.
# Source: EUCAST Expected Resistant Phenotypes v1.2 (13 January 2023), reviewed against the
# PDF on 2026-12-07 (logbook Session 21):
# - Table 1 header: all Enterobacterales are expected resistant to benzylpenicillin,
#   glycopeptides, lipoglycopeptides, fusidic acid, macrolides (with some exceptions:
#   azithromycin for typhoid/paratyphoid, erythromycin for travellers' diarrhoea),
#   lincosamides, streptogramins, rifampicin and oxazolidinones.
# - Rule 1.7 (Klebsiella pneumoniae complex): ampicillin/amoxicillin and ticarcillin.
# - Escherichia coli has no species row: only the Enterobacterales header applies.
# - Table 4 header: all Gram-positive bacteria are expected resistant to aztreonam,
#   temocillin, polymyxin B/colistin and nalidixic acid; rule 4.5 (S. aureus and other
#   coagulase-negative staphylococci): ceftazidime.
# Drug names follow the DRIAMS id-table column names (variants such as
# "Penicillin_with_meningitis" are listed too); an entry whose column does not exist simply
# never matches. Azithromycin is kept out because of EUCAST's footnote. Daptomycin is not in
# the EUCAST table but has no activity against Gram-negative bacteria; it is kept.
# None of the three project pairs (S. aureus-oxacillin, E. coli-ceftriaxone,
# K. pneumoniae-ceftriaxone) is an expected-resistant combination, so the frozen splits are
# unaffected.
# Fix (2026-12): the earlier list had E. coli / ampicillin, which is NOT intrinsic.
_ENTEROBACTERALES_EXPECTED_R = (
    "Penicillin",
    "Penicillin_with_endokarditis",
    "Penicillin_with_meningitis",
    "Penicillin_with_other_infections",
    "Penicillin_with_pneumonia",
    "Penicillin_without_endokarditis",
    "Penicillin_without_meningitis",
    "Vancomycin",
    "Vancomycin_GRD",
    "Teicoplanin",
    "Teicoplanin_GRD",
    "Dalbavancin",
    "Oritavancin",
    "Telavancin",
    "Fusidic acid",
    "Erythromycin",
    "Clarithromycin",
    "Clindamycin",
    "Quinupristin-Dalfopristin",
    "Rifampicin",
    "Rifampicin_1mg-l",
    "Linezolid",
    "Tedizolid",
    "Daptomycin",
)
_GRAM_POSITIVE_EXPECTED_R = ("Aztreonam", "Temocillin", "Polymyxin B", "Colistin", "Nalidixic acid")

INTRINSIC_RESISTANCE: frozenset[tuple[str, str]] = frozenset(
    {
        ("Klebsiella pneumoniae", "Ampicillin-Amoxicillin"),
        ("Klebsiella pneumoniae", "Ampicillin"),
        ("Klebsiella pneumoniae", "Amoxicillin"),
        ("Klebsiella pneumoniae", "Ticarcillin"),
        ("Staphylococcus aureus", "Ceftazidime"),
        *(("Staphylococcus aureus", d) for d in _GRAM_POSITIVE_EXPECTED_R),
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
