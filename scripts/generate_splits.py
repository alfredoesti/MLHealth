"""Generate and freeze patient-level splits for the 3 target pairs.

Usage:
    python scripts/generate_splits.py

Writes to data/splits/{species}_{drug}/ (created if absent).
Requires MLSALUD_DATA_DIR to be set.

WARNING: Running this script regenerates the frozen splits.
Only do this with team agreement (see MILESTONES.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.labels import apply_labels
from amr_maldi.paths import strat_csv
from amr_maldi.splits import (
    patient_base,
    save_splits,
    stratified_group_cv_on_train,
    stratified_group_holdout,
    temporal_split,
)

YEARS = [2015, 2016, 2017, 2018]
TEMPORAL_TEST_YEAR = 2018

PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]

SEED = 42
LABEL_RULES = "R=1,S=0,I=1,discard=-/NaN/mixed"
GROUP_DEF = (
    "numeric patient base of patient_no (format {num}_{year}_{species}); "
    "the same patient is kept in one partition across years"
)


def pair_dirname(species: str, drug: str) -> str:
    return f"{species.replace(' ', '_')}_{drug}"


def load_pair(species: str, drug: str) -> pd.DataFrame:
    frames = []
    for yr in YEARS:
        df = pd.read_csv(strat_csv(yr), low_memory=False)
        df["year"] = yr
        # Exact species match — no MIX! entries
        sub = df[df["species"] == species].copy()
        sub["label"] = apply_labels(sub, "species", drug, species).values
        frames.append(sub)
    combined = pd.concat(frames, ignore_index=True)
    # Keep only rows with valid label (non-NaN)
    return combined.dropna(subset=["label"]).reset_index(drop=True)


def run(output_root: Path | None = None) -> None:
    if output_root is None:
        output_root = Path(__file__).parent.parent / "data" / "splits"

    for species, drug in PAIRS:
        print(f"\n{'=' * 60}")
        print(f"Processing: {species} / {drug}")

        df = load_pair(species, drug)
        print(f"  {len(df)} labelled spectra after filtering")

        codes = df["code"].values
        groups = patient_base(df["patient_no"].values)
        labels = df["label"].values.astype(float)
        years = df["year"].values

        # 1. Hold-out split (80/20 by group, stratified)
        train_idx, test_idx = stratified_group_holdout(groups, labels, test_size=0.2, seed=SEED)
        print(
            f"  Holdout: {len(train_idx)} train / {len(test_idx)} test  "
            f"({len(np.unique(groups[train_idx]))} / {len(np.unique(groups[test_idx]))} patients)"
        )

        # 2. Stratified, grouped, seeded CV folds on the train portion
        cv_folds = stratified_group_cv_on_train(groups, labels, train_idx, n_splits=5, seed=SEED)
        for i, (tr, va) in enumerate(cv_folds):
            print(
                f"  CV fold {i}: {len(tr)} train / {len(va)} val  "
                f"({len(np.unique(groups[tr]))} / {len(np.unique(groups[va]))} patients)"
            )

        # 3. Temporal split (2015-2017 → 2018)
        temp_train, temp_test = temporal_split(years, groups, test_year=TEMPORAL_TEST_YEAR)
        print(
            f"  Temporal: {len(temp_train)} train (2015-2017) / "
            f"{len(temp_test)} test (2018)  "
            f"({len(np.unique(groups[temp_train]))} / {len(np.unique(groups[temp_test]))} patients)"
        )

        out_dir = output_root / pair_dirname(species, drug)
        meta = {
            "pair": {"species": species, "drug": drug},
            "seed": SEED,
            "label_rules": LABEL_RULES,
            "group_def": GROUP_DEF,
            "temporal_test_year": TEMPORAL_TEST_YEAR,
            "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)",
            "hospital_split": "not generated — B/C/D data not downloaded",
        }

        save_splits(
            {
                "holdout_train": train_idx,
                "holdout_test": test_idx,
                "cv_folds": cv_folds,
                "temporal_train": temp_train,
                "temporal_test": temp_test,
                "codes": codes,
                "groups": groups,
                "labels": labels,
                "years": years,
            },
            out_dir,
            meta,
        )
        print(f"  Saved to {out_dir}")

        # Verify file sizes
        for f in sorted(out_dir.glob("*.csv")):
            size_kb = f.stat().st_size / 1024
            status = "OK" if size_kb < 1024 else "!! EXCEEDS 1 MB !!"
            print(f"    {f.name}: {size_kb:.1f} KB  {status}")

    print("\nAll pairs done.")


if __name__ == "__main__":
    run()
