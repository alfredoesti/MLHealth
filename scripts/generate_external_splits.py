"""Generate the frozen external-site (DRIAMS-B/C/D) test partitions for the 3 pairs.

Usage:
    python scripts/generate_external_splits.py              # first generation (all sites)
    python scripts/generate_external_splits.py --add-proxy  # only cells with proxy labels

Writes data/splits/{pair}/external/{site}_test.csv (code, site, year; no labels) and
data/splits/{pair}/external/metadata.json (label counts, low-power flags, hashes).
The training source for the cross-hospital study is DRIAMS-A `holdout_train`.

These are EXTERNAL TEST SETS: never use them for training, tuning or preprocessing.
Requires MLSALUD_DATA_DIR. Regenerating requires team agreement (see MILESTONES.md).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

from amr_maldi.data import SPLITS_DIR, pair_dirname
from amr_maldi.external import (
    EXTERNAL_SITES,
    EXTERNAL_YEAR,
    PROXY_LABELS,
    PROXY_MIN_PER_CLASS,
    external_test_codes,
    label_columns,
    label_summary,
    labelled_site_spectra,
    proxy_sufficient,
    record_unavailable,
    save_external_split,
)
from amr_maldi.paths import clean_csv, site_dir

PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]


def site_frame(site: str, species: str, drug: str) -> pd.DataFrame:
    clean = pd.read_csv(clean_csv(EXTERNAL_YEAR, site), low_memory=False)
    binned_dir = site_dir(site) / "binned_6000" / str(EXTERNAL_YEAR)
    binned_codes = [f[:-4] for f in os.listdir(binned_dir) if f.endswith(".txt")]
    return labelled_site_spectra(
        clean, binned_codes, species, drug, label_columns(species, drug, site)
    )


def add_proxy_cells() -> None:
    """Add the proxy-label cells (external.PROXY_LABELS) to existing frozen external splits.

    Only a cell recorded as not available is (re)computed; every other file is untouched.
    The cell is evaluated only with >= PROXY_MIN_PER_CLASS resistant and susceptible spectra.
    """
    for (species, drug, site), columns in PROXY_LABELS.items():
        pair_dir = SPLITS_DIR / pair_dirname(species, drug)
        ext_dir = pair_dir / "external"
        meta = json.loads((ext_dir / "metadata.json").read_text(encoding="utf-8"))
        if meta["sites"].get(site, {}).get("available", True) is not False:
            raise FileExistsError(f"{species} / {drug} / {site} is already frozen")
        run_meta = {k: meta[k] for k in ("pair", "label_rules", "train_source", "year")}
        source = f"{' then '.join(columns)} (proxy for {drug})"
        df = site_frame(site, species, drug)
        train_codes = pd.read_csv(pair_dir / "holdout_train.csv")["code"]
        codes = external_test_codes(train_codes, df["code"], site) if len(df) else []
        summary = label_summary(df.set_index("code").loc[codes, "label"]) if len(df) else None
        if summary is None or not proxy_sufficient(summary):
            n_r = summary["n_resistant"] if summary else 0
            n_s = summary["n_susceptible"] if summary else 0
            reason = (
                f"no {drug} results; proxy {source} gives R={n_r}, S={n_s} "
                f"(< {PROXY_MIN_PER_CLASS} per class)"
            )
            record_unavailable(ext_dir, site, reason, run_meta)
            print(f"{species} / {drug} / {site}: NOT AVAILABLE ({reason})")
            continue
        summary["label_source"] = source
        save_external_split(ext_dir, site, codes, summary, run_meta)
        print(
            f"{species} / {drug} / {site}: n={summary['n_spectra']} "
            f"R={summary['n_resistant']} S={summary['n_susceptible']} label={source}"
        )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Frozen external-site test partitions")
    ap.add_argument("--add-proxy", action="store_true", help="only add proxy-label cells")
    if ap.parse_args([] if argv is None else argv).add_proxy:
        add_proxy_cells()
        return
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
            df = site_frame(site, species, drug)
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
    main(sys.argv[1:])
