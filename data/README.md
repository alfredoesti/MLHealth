# Data

DRIAMS data is **never versioned**. Download DRIAMS-A from Dryad (doi:10.5061/dryad.bzkh1899q),
place it anywhere on your machine, and set the environment variable:

```
$env:MLSALUD_DATA_DIR = "D:\DRIAMS"   # PowerShell (Windows)
export MLSALUD_DATA_DIR=/data/DRIAMS   # bash (Linux/Mac)
```

Respect the DRIAMS licence and cite Weis et al. 2022. Never attempt to re-identify anyone.
Never copy data into the repository directory.

- `data/raw/`, `data/processed/`: ignored by git; not used (data lives at MLSALUD_DATA_DIR).
- `data/splits/`: patient-level split indices. **These are versioned and frozen.**

## data/splits/ — frozen splits

Generated on 2026-11-28 by `scripts/generate_splits.py` with seed 42.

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

Each CSV contains four columns: `code` (spectrum UUID), `group` (patient_no),
`label` (0.0 or 1.0), `year`.

### How splits were generated

1. Load all strat CSVs for 2015–2018 from MLSALUD_DATA_DIR.
2. Filter to exact species match (no MIX! prefix rows).
3. Apply label rules: R=1, S=0, I→1, discard `-`/NaN/mixed patterns.
4. Use `patient_no` as group key (format `{num}_{year}_{species}`).
5. `stratified_group_holdout(test_size=0.2, seed=42)` — groups as a whole.
6. `group_cv_on_train(n_splits=5)` on the 80 % train portion.
7. `temporal_split(test_year=2018)` — train 2015–2017, test 2018, patients removed from train if they appear in 2018.

### Pairs generated

| Species | Drug | Labelled spectra | Train | Test |
|---------|------|-----------------|-------|------|
| Staphylococcus aureus | Oxacillin | 3790 | ~3032 | ~758 |
| Escherichia coli | Ceftriaxone | 4961 | ~3969 | ~992 |
| Klebsiella pneumoniae | Ceftriaxone | 2860 | ~2288 | ~572 |

Exact counts are in each `metadata.json`.

### Residual leakage note

`patient_no` already encodes year+species (`{num}_{year}_{species}`), making it a
de-facto composite key. The same underlying real patient appearing in both 2016 and
2017 would have two different `patient_no` values and could land in different CV folds.

For the **temporal split**, this risk is absent: the year is embedded in the key,
so a 2016 patient_no can never appear in the 2018 test set.

This is documented as DEFAULT – pending team validation.
See `tests/test_splits_real.py::test_residual_leakage_risk_documented`.

### Hospital split

`hospital_split()` is implemented in `splits.py` but no files are generated
for other sites because DRIAMS-B/C/D are not yet downloaded.

### ⚠️ The test set is frozen

Do **not** evaluate any model on `holdout_test.csv` or `temporal_test.csv`
until the final evaluation run. These files exist in the repo for reproducibility
but must remain untouched during development.
Anti-leakage tests in `tests/test_splits_real.py` verify zero patient overlap
between train and test.
