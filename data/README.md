# Data

DRIAMS data is **never versioned**. Download DRIAMS-A from Dryad (doi:10.5061/dryad.bzkh1899q),
place it anywhere on your machine, and set the environment variable:

```
$env:MLSALUD_DATA_DIR = "D:\DRIAMS"   # PowerShell (Windows)
export MLSALUD_DATA_DIR=/data/DRIAMS   # bash (Linux/Mac)
```

Respect the DRIAMS licence and cite Weis et al. 2022. Never attempt to re-identify anyone.
Never copy data into the repository directory.

- `data/raw/`, `data/processed/`: ignored by git. `data/raw/` is not used (data lives at MLSALUD_DATA_DIR);
  `data/processed/spectra_cache/` holds the `.npy` cache of binned spectra written on first use.
- `data/splits/`: patient-level split indices. **These are versioned and frozen.**

## data/splits/ — frozen splits

First generated on 2026-11-28 and regenerated on 2026-12-06 (numeric patient base, Session 16)
by `scripts/generate_splits.py` with seed 42.

### Directory layout

```
data/splits/
  {Species}_{Drug}/
    holdout_train.csv      # 80 % of labelled spectra (by group)
    holdout_test.csv       # 20 % hold-out — FROZEN, do not evaluate until final run
    cv_fold0_train.csv     # Fold 0 train (from holdout_train only)
    cv_fold0_val.csv       # Fold 0 validation
    ...                    # cv_fold1 ... cv_fold4
    temporal_train.csv     # Years 2015-2017
    temporal_test.csv      # Year 2018 — FROZEN, do not evaluate until final run
    metadata.json          # Generation metadata and SHA-256 hashes
```

Each CSV contains four columns: `code` (spectrum UUID), `group` (patient key; see below),
`label` (0.0 or 1.0), `year`.

### How splits were generated

1. Load all strat CSVs for 2015–2018 from MLSALUD_DATA_DIR.
2. Filter to exact species match (no MIX! prefix rows).
3. Apply label rules: R=1, S=0, I→1, discard `-`/NaN/mixed patterns.
4. Group key = numeric patient base of `patient_no` (`splits.patient_base`; `patient_no`
   has the format `{num}_{year}_{species}`, so the year is stripped).
5. `stratified_group_holdout(test_size=0.2, seed=42)` — groups as a whole.
6. `stratified_group_cv_on_train(n_splits=5, seed=42)` (seeded StratifiedGroupKFold)
   on the 80 % train portion.
7. `temporal_split(test_year=2018)` — train 2015–2017, test 2018, patients removed from train if they appear in 2018.

### Pairs generated

Regenerated on 2026-12-06 with the numeric-patient-base grouping (spectra / patients):

| Species | Drug | Labelled spectra | Holdout train | Holdout test | Temporal train (2015-2017) | Temporal test (2018) |
|---------|------|-----------------|---------------|--------------|----------------------------|----------------------|
| Staphylococcus aureus | Oxacillin | 3790 | 3011 / 1355 | 779 / 338 | 2275 / 1107 | 1204 / 586 |
| Escherichia coli | Ceftriaxone | 4961 | 3941 / 1836 | 1020 / 459 | 3366 / 1585 | 1386 / 710 |
| Klebsiella pneumoniae | Ceftriaxone | 2860 | 2320 / 1058 | 540 / 265 | 1929 / 916 | 775 / 407 |

Exact counts (and resistant counts for the non-test partitions) are in each `metadata.json`.

### Cross-year patients (fixed and regenerated on 2026-12-06)

`patient_no` encodes year+species (`{num}_{year}_{species}`). The splits committed on
2026-11-28 used the full `patient_no` as group key, so the same patient seen in two
years had two keys and could be in train and test at the same time (holdout train/test
share 47 / 29 / 40 numeric bases for E. coli / K. pneumoniae / S. aureus). The same
applies to the temporal split: a patient seen in 2016 and again in 2018 stayed in train
(66 / 45 / 72 shared bases between temporal train and the 2018 test).

`scripts/generate_splits.py` now groups by the numeric base, and the committed CSVs
were regenerated with it on 2026-12-06 (logbook Session 16). The `group` column now
holds the numeric base. `tests/test_splits_real.py::test_zero_patient_base_overlap`
enforces zero overlap between train and test (holdout and temporal). Every result
produced before this date used the old splits and must be rerun.

Measured on the DRIAMS-A id tables (2015-2018): no `patient_no` of the three labelled
pairs breaks the `{num}_{year}_{species}` format (the 27,604 `nan_{year}_{species}`
rows of the full table belong to other species/unlabelled rows). Bases seen in more
than one year: 155 / 159 / 88 (S. aureus / E. coli / K. pneumoniae). Their resistance
label agrees across consecutive years in 95% / 89% / 95% of cases (shuffled null:
57% / 53% / 58%), which supports reading the base as a patient identifier.

### Hospital split

`hospital_split()` is implemented in `splits.py`. The cross-hospital study does not use it:
the external test sets are built by `scripts/generate_external_splits.py` (see the
`external/` section below; Sessions 7 and 21).

### ⚠️ The test set is frozen

The single pre-registered final evaluation was run once on 2026-12-07/08 (logbook
Sessions 24-25): **no further evaluation** on `holdout_test.csv`, `temporal_test.csv` or the
external sets is allowed. These files exist in the repo for reproducibility and may only
be read by structural integrity tests (`code`, `group`, `year`, `site` columns).
Anti-leakage tests in `tests/test_splits_real.py` verify zero patient overlap
between train and test.

## data/splits/{pair}/external/ — external-site test sets (DRIAMS-B/C/D)

Generated on 2026-11-30 by `scripts/generate_external_splits.py` (functions in
`src/amr_maldi/external.py`). **Frozen external test set**: never used for training,
tuning, normalisation or bin selection; only the final evaluation script may load
their labels (re-derived from each site's `2018_clean.csv` with the same rules as A).

```
data/splits/{Species}_{Drug}/external/
  B_test.csv, C_test.csv, D_test.csv   # code, site, year (2018) — NO labels
  metadata.json                        # label counts, low-power flags, SHA-256 hashes
```

- Source data: `DRIAMS-{B,C,D}/id/2018/2018_clean.csv` crossed with the file names in
  `binned_6000/2018/` (only spectra that have a binned file and a valid label).
- **No patient_no**: B/C/D ship no `*_strat.csv`, so spectra cannot be grouped by
  patient. External uncertainty is reported with a **spectrum-level bootstrap**, which
  may underestimate variance if a patient contributes several spectra.
- Training source for the cross-hospital study: DRIAMS-A `holdout_train.csv`.
- Tests: `tests/test_external.py` (hashes, no label column, zero code overlap with every
  DRIAMS-A partition and between sites).

| Pair | B (R / S) | C (R / S) | D (R / S) |
|---|---|---|---|
| S. aureus / Oxacillin | 21 / 325 **(low power)** | 41 / 697 | not available (no oxacillin/cefoxitin results at D) |
| E. coli / Ceftriaxone | 45 / 168 | 151 / 765 | 198 / 1796 |
| K. pneumoniae / Ceftriaxone | 18 / 134 **(low power)** | 55 / 311 | 123 / 2028 |

Low power = fewer than 30 resistant spectra; results for those cells must be reported
as low-power (wide bootstrap intervals), not as evidence of (non-)transfer.
