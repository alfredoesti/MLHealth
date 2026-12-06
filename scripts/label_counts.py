"""Count AST labels per year, species-drug pair, and label type for the 3 target pairs.

Usage:
    python scripts/label_counts.py

Requires MLSALUD_DATA_DIR to be set.

Reference prevalences (2015-2018, strat CSVs, exact species match):
    S. aureus  / Oxacillin:   726 R  / 3790 total (R+S+I)
    E. coli    / Ceftriaxone: 1085 R / 4961 total
    K. pneum.  / Ceftriaxone: 433 R + 16 I = 449 resistant / 2860 total
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd

from amr_maldi.labels import label_counts
from amr_maldi.paths import strat_csv

PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]

YEARS = [2015, 2016, 2017, 2018]

# Reference counts from Weis et al. 2022 / known dataset facts
REFERENCE = {
    ("Staphylococcus aureus", "Oxacillin"): {
        "total_R": 726,
        "total_clean": 3790,
        "note": "726 R / 3790 (R+S+I)",
    },
    ("Escherichia coli", "Ceftriaxone"): {
        "total_R": 1085,
        "total_clean": 4961,
        "note": "1085 R / 4961 (R+S+I)",
    },
    ("Klebsiella pneumoniae", "Ceftriaxone"): {
        "total_R": 433,
        "total_I": 16,
        "total_clean": 2860,
        "note": "433 R + 16 I = 449 resistant / 2860 (R+S+I)",
    },
}


def load_all_years() -> dict[int, pd.DataFrame]:
    dfs = {}
    for yr in YEARS:
        path = strat_csv(yr)
        dfs[yr] = pd.read_csv(path, low_memory=False)
        print(f"  Loaded {yr}: {len(dfs[yr])} rows")
    return dfs


def run():
    print("Loading strat CSVs...")
    dfs = load_all_years()

    for species, drug in PAIRS:
        print(f"\n{'=' * 70}")
        print(f"Pair: {species} / {drug}")
        print(f"{'=' * 70}")

        totals: dict[str, int] = {"R": 0, "S": 0, "I": 0, "not_tested": 0, "mixed": 0}
        sep = "-" * 56
        print("Year    R      S      I  not_tested   mixed    total")
        print(sep)

        for yr in YEARS:
            df = dfs[yr]
            # Exact species match — exclude MIX! prefixed entries
            sub = df[df["species"] == species]
            c = label_counts(sub, drug)
            print(
                f"{yr:>6}  {c['R']:>6}  {c['S']:>6}  {c['I']:>6}  "
                f"{c['not_tested']:>10}  {c['mixed']:>6}  {c['total']:>7}"
            )
            for k in totals:
                totals[k] += c[k]

        total_clean = totals["R"] + totals["S"] + totals["I"]
        print(sep)
        print(
            f"{'TOTAL':>6}  {totals['R']:>6}  {totals['S']:>6}  {totals['I']:>6}  "
            f"{totals['not_tested']:>10}  {totals['mixed']:>6}  "
            f"{sum(totals.values()):>7}"
        )
        print(f"\n  Computed: {totals['R']} R  /  {total_clean} total (R+S+I)")
        ref = REFERENCE.get((species, drug))
        if ref:
            print(f"  Reference: {ref['note']}")
            discrepancy = False
            if totals["R"] != ref["total_R"]:
                print(
                    f"  !! R count mismatch: got {totals['R']}, expected {ref['total_R']}"
                    f" (diff={totals['R'] - ref['total_R']})"
                )
                discrepancy = True
            if total_clean != ref["total_clean"]:
                print(
                    f"  !! Clean total mismatch: got {total_clean}, expected {ref['total_clean']}"
                    f" (diff={total_clean - ref['total_clean']})"
                )
                discrepancy = True
            if not discrepancy:
                print("  OK: counts match reference.")


if __name__ == "__main__":
    run()
