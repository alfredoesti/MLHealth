"""Generate the frozen external-site (DRIAMS-B/C/D) test partitions for the 3 pairs.

Usage:
    python scripts/generate_external_splits.py

Writes data/splits/{pair}/external/{site}_test.csv (code, site, year; no labels) and
data/splits/{pair}/external/metadata.json (label counts, low-power flags, hashes).
The training source for the cross-hospital study is DRIAMS-A `holdout_train`.

These are EXTERNAL TEST SETS: never use them for training, tuning or preprocessing.
Requires MLSALUD_DATA_DIR. Regenerating requires team agreement (see MILESTONES.md).
"""

from __future__ import annotations

import os

import pandas as pd

from amr_maldi.data import SPLITS_DIR, pair_dirname
from amr_maldi.external import (
    EXTERNAL_SITES,
    EXTERNAL_YEAR,
    external_test_codes,
    label_summary,
    labelled_site_spectra,
    record_unavailable,
    save_external_split,
)
from amr_maldi.paths import clean_csv, site_dir

PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]


def main() -> None:
    for species, drug in PAIRS:
        pair_dir = SPLITS_DIR / pair_dirname(species, drug)
        ext_dir = pair_dir / "external"
        if ext_dir.exists():
            raise FileExistsError(
                f"{ext_dir} already exists: external splits are frozen. "
                "Remove it manually only with team agreement."
            )
        train_codes = pd.read_csv(pair_dir / "holdout_train.csv")["code"]
        run_meta = {
            "pair": {"species": species, "drug": drug},
            "label_rules": "R=1,S=0,I=1,discard=-/NaN/mixed (same as DRIAMS-A)",
            "train_source": "DRIAMS-A holdout_train.csv",
            "year": EXTERNAL_YEAR,
        }
        for site in EXTERNAL_SITES:
            clean = pd.read_csv(clean_csv(EXTERNAL_YEAR, site), low_memory=False)
            binned_dir = site_dir(site) / "binned_6000" / str(EXTERNAL_YEAR)
            binned_codes = [f[:-4] for f in os.listdir(binned_dir) if f.endswith(".txt")]
            df = labelled_site_spectra(clean, binned_codes, species, drug)
            if df.empty:
                reason = f"no {drug} results for {species} at DRIAMS-{site}"
                record_unavailable(ext_dir, site, reason, run_meta)
                print(f"{species} / {drug} / {site}: NOT AVAILABLE ({reason})")
                continue
            codes = external_test_codes(train_codes, df["code"], site)
            summary = label_summary(df.set_index("code").loc[codes, "label"])
            save_external_split(ext_dir, site, codes, summary, run_meta)
            flag = "  LOW POWER" if summary["low_power"] else ""
            print(
                f"{species} / {drug} / {site}: n={summary['n_spectra']} "
                f"R={summary['n_resistant']} S={summary['n_susceptible']}{flag}"
            )


if __name__ == "__main__":
    main()
