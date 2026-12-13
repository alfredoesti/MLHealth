# Logbook (Bitacora)

Per-session work diary. Add a new entry **at the bottom** each session (most recent last). Do not edit old entries except to fix mistakes. Written in English.

## Template

```
### YYYY-MM-DD · Author · Session N · Milestone(s): Mx
**Session goal:**
**What was done:**
- ...
**Decisions (and why):**
- ...
**Results / numbers (with config and seed):**
- ...
**Problems / open questions:**
- ...
**Files, branches and PRs touched:**
- ...
**Concrete next step:**
- ...
```

---

### 2026-11-03 · Alfredo · Session 0 · Milestone: M0
**Session goal:** Define the scope and create the repository scaffolding.
**What was done:**
- Chose Project 1 (AMR from MALDI-TOF, DRIAMS).
- Wrote README, rules (`CONTRIBUTING.md`), repo guide (`docs/GUIDE.md`), CI, logbook and milestones.
**Decisions (and why):**
- Core questions: RQ-c (temporal / cross-hospital generalisation) and RQ-d (calibration and abstention), with RQ-a/b/e optional. They fit the grading rubric (experimental rigour, clinical reading).
- We do not follow the suggested weekly calendar; the milestones in `MILESTONES.md` replace it.
- Everything in the repo is written in English.
**Problems / open questions:**
- Fill in team names and areas in the README.
**Concrete next step:**
- Protect `main`, add teammates as collaborators, and start M1 (download DRIAMS-A and build the splits).

---

### 2026-11-28 · Alfredo · Session 1 · Milestone: M1 (PR 1/2)
**Session goal:** Implement data foundations for M1: paths, labels, EDA, notebook, fix docs.
**What was done:**
- Created `src/amr_maldi/paths.py`: data directory validation and path helpers for strat/clean/binned CSVs.
- Attempted maldi-learn install: FAILED due to dependency conflict — maldi-learn requires numpy<2.0, which conflicts with shap (numpy>=2) and contourpy (numpy>=2.0); uninstalled immediately and restored compatible versions. pandas used instead.
- Created `src/amr_maldi/labels.py`: label parsing (R=1, S=0, I→1, discards -, NaN, mixed patterns like 'R(1), S(1)'); INTRINSIC_RESISTANCE list (minimal, needs team expansion).
- Created `src/amr_maldi/eda.py`: EDA helper functions (spectrum_counts_per_year, spectra_per_patient_stats, prevalence_by_year, workstation_counts, preprocessed_without_antibiogram).
- Created `scripts/label_counts.py`: counted labels per year and pair; all 3 reference counts matched.
- Executed `notebooks/01_eda.ipynb`: full EDA with patient-level analysis and D2 conclusion.
- Fixed `docs/MILESTONES.md` and `README.md`: data lives in MLSALUD_DATA_DIR, not data/raw/.
- Added `[data]` optional dep to pyproject.toml with maldi-learn note.
- Created tests: test_paths.py (10 tests), test_labels.py (20 tests), test_eda.py (11 tests).
**Decisions (and why):**
- DEFAULT – pending team validation: patient_no used as group key for splits. Format `{num}_{year}_{species}` already encodes year, making it a de-facto composite key. Numeric bases overlap between years (2016 vs 2017: 1424 shared), so same real patient can appear with different patient_nos across years → residual leakage in CV splits (documented in test). For temporal splits, year is in the key → no cross-year leak.
- DEFAULT – pending team validation: maldi-learn NOT used due to numpy<2 requirement conflicting with shap/contourpy; pandas reads binned CSVs directly.
- DEFAULT – pending team validation: INTRINSIC_RESISTANCE in labels.py is minimal (only E.coli/Ampicillin-Amoxicillin); team must expand from EUCAST tables.
**Results / numbers (with config and seed):**
- Total spectra (strat/binned): 111,257 (2015: 3,198 / 2016: 34,868 / 2017: 43,122 / 2018: 30,069)
- Total preprocessed: 145,341 (23.5% without id/ entry = no antibiogram)
- S. aureus/Oxacillin: 6,994 spectra, 2,612 patients, R=726, tested=3,790, prevalence=0.192 ✓ ref: 726/3790
- E. coli/Ceftriaxone: 7,320 spectra, 2,785 patients, R=1,085, tested=4,961, prevalence=0.219 ✓ ref: 1085/4961
- K. pneumoniae/Ceftriaxone: 3,921 spectra, 1,572 patients, R=433 (I=16), tested=2,860, prevalence=0.151 ✓ ref: 433R+16I/2860
- Spectra/patient (all years): mean=2.47, median=1.0, max=737, p95=6.0
- Workstations: Blood, DeepTissue, Urine, Respiratory, Others (see notebook)
**Problems / open questions:**
- INTRINSIC_RESISTANCE: team needs to review and expand from EUCAST tables.
- maldi-learn incompatible with numpy>=2 required by shap; pandas used instead.
- Residual leakage in CV splits (same patient across years with different patient_no keys); team should decide.
**Files, branches and PRs touched:**
- Branch: feat/m1-data-foundations
- New files: src/amr_maldi/paths.py, src/amr_maldi/labels.py, src/amr_maldi/eda.py, scripts/label_counts.py, notebooks/01_eda.ipynb, tests/test_paths.py, tests/test_labels.py, tests/test_eda.py
- Modified: docs/MILESTONES.md, README.md, pyproject.toml
**Concrete next step:**
- PR 2: feat/m1-frozen-splits — extend splits.py, generate data/splits/, anti-leakage tests.

---

### 2026-11-28 · Alfredo · Session 2 · Milestone: M1 (PR 2/2)
**Session goal:** Generate frozen patient-level splits and anti-leakage test suite.
**What was done:**
- Extended `src/amr_maldi/splits.py` (without changing existing signatures): added stratified_group_holdout, group_cv_on_train, hospital_split, save_splits, load_splits.
- Created `scripts/generate_splits.py`: generates data/splits/ for 3 pairs (seed=42).
- Generated `data/splits/` for all 3 pairs: holdout (80/20), 5-fold CV, temporal (2015-2017→2018).
- Created `tests/test_splits_real.py`: anti-leakage tests on real saved splits (hash verification, zero group overlap, temporal year checks, file size checks).
- Added 9 new synthetic tests to `tests/test_splits.py` (new functions tested without real data).
- Updated `data/README.md`: documents splits layout, generation procedure, frozen test set warning.
- Updated MILESTONES.md: M1 complete pending PR merges.
**Decisions (and why):**
- DEFAULT – pending team validation: All splits use full patient_no as group key (same as PR 1 decision). Temporal split is leakage-free by construction (year in key). CV splits have residual cross-year patient identity risk (quantified: 82/83/58 numeric patient bases appear in >1 year for the 3 pairs), documented in test_residual_leakage_risk_quantified with a UserWarning.
- Review (Session 2): initially CHANGES REQUIRED. Two blocking issues found and fixed: (1) holdout_test.csv and temporal_test.csv had labels — removed (save_splits now omits labels from test partitions, test CSV contains code/group/year only); (2) test_residual_leakage_risk_documented always passed (assert True) — replaced with test_residual_leakage_risk_quantified that actually measures cross-year patient overlap and emits a warning with the count.
- hospital_split implemented and tested synthetically; no data/splits/ files generated for B/C/D (not downloaded). Files will be generated when data is available.
**Results / numbers (with config and seed=42):**
- S. aureus/Oxacillin: 3,790 labelled → 3,060 train / 730 test (1,473/368 patients); temporal: 2,586/1,204; 82 cross-year patient IDs in train
- E. coli/Ceftriaxone: 4,961 labelled → 4,010 train / 951 test (1,953/488 patients); temporal: 3,575/1,386; 83 cross-year patient IDs in train
- K. pneumoniae/Ceftriaxone: 2,860 labelled → 2,283 train / 577 test (1,136/283 patients); temporal: 2,085/775; 58 cross-year patient IDs in train
- All CSV files < 1 MB (largest: holdout_train E.coli = 311.7 KB); test CSVs do NOT contain labels
- 86 tests pass (47 from PR1 + 11 new synthetic + 28 anti-leakage on real splits), 3 warnings (expected)
- Zero group overlap in ALL partitions verified by pytest
**Problems / open questions:**
- INTRINSIC_RESISTANCE list still minimal — same open question as PR 1.
- Team must decide whether to group by numeric patient base across years before M2 (cross-year risk: 58-83 bases per pair).
- DRIAMS-B/C/D not downloaded; hospital_split files pending.
**Files, branches and PRs touched:**
- Branch: feat/m1-frozen-splits (stacked on feat/m1-data-foundations)
- Modified: src/amr_maldi/splits.py, tests/test_splits.py, tests/test_splits_real.py, docs/BITACORA.md, docs/MILESTONES.md, data/README.md, CONTRIBUTING.md, .gitignore
- New: scripts/generate_splits.py, data/splits/ (3 pair dirs, 14 CSVs + 3 metadata.json each)
**Concrete next step:**
- Team merges PR 1, then PR 2, then starts M2 (evaluation pipeline and baseline).

---

### 2026-11-30 · Alfredo · Session 3 · Milestone: M1 (PR 2/2, CI fix)
**Session goal:** Fix the red CI on PR #2 (split hash mismatch).
**What was done:**
- Diagnosed `test_hashes_match_metadata` failing on Linux CI for all 3 pairs: with `core.autocrlf=true` on Windows the CSVs were written and hashed with CRLF, but git stores them with LF, so the hashes in `metadata.json` did not match the checked-out bytes on Linux.
- Added `.gitattributes` with `data/splits/** text eol=lf` so split files are checked out with LF on every OS.
- `save_splits` now writes CSVs and `metadata.json` with explicit LF line endings.
- Recomputed the SHA-256 values in the 3 `metadata.json` files on the LF bytes (approved by Alfredo). Only the hash strings changed; the split CSVs (assignments, codes, groups, labels) are byte-identical in git.
- Regression tests: `test_save_splits_writes_lf_only`, `test_gitattributes_forces_lf_for_splits`.
**Decisions (and why):**
- Normalise to LF rather than make the hash check line-ending-agnostic: the frozen files keep a single canonical byte representation.
**Results / numbers (with config and seed):**
- 88 tests pass locally (3 expected warnings).
**Problems / open questions:**
- CONTRIBUTING.md now says the frozen test CSVs must never be loaded outside the final evaluation script, but `tests/test_splits_real.py` reads `holdout_test.csv` / `temporal_test.csv` (code/group/year only, no labels) for the overlap checks. The team should decide whether these structural anti-leakage checks are an allowed exception.
**Files, branches and PRs touched:**
- Branch `feat/m1-frozen-splits` (PR #2): `.gitattributes`, `src/amr_maldi/splits.py`, `tests/test_splits.py`, `data/splits/*/metadata.json`, `docs/BITACORA.md`.
**Concrete next step:**
- Start M2 on `feat/m2-eval-pipeline`, stacked on `feat/m1-frozen-splits`.

---

### 2026-11-30 · Alfredo · Session 4 · Milestone: M2
**Session goal:** Build the shared evaluation pipeline and run LR / LightGBM / MLP baselines with CV (stacked on PR #2 while M1 is under review).
**What was done:**
- `src/amr_maldi/data.py`: loads development partitions only (`load_partition` raises `PermissionError` for any `*test*` partition, per CONTRIBUTING.md), CV folds, and DRIAMS binned spectra (`binned_6000/{year}/{code}.txt`, 6000 bins) with a git-ignored `.npy` cache in `data/processed/spectra_cache/`.
- `src/amr_maldi/evaluation.py`: `cross_validate` (fresh model per fold, fit on train fold, score val fold with the frozen `metrics.evaluate`) and `summarize` (mean +- sample std).
- `src/amr_maldi/models/`: `build_model` for `logreg`, `lightgbm`, `mlp`; scaling is inside the sklearn pipeline so it is fitted on the training fold only.
- `src/amr_maldi/run.py` + `configs/baseline_cv.yaml`: `python -m amr_maldi.run --config configs/baseline_cv.yaml` writes `results/baseline_cv/{cv_per_fold.csv, cv_summary.csv, run_info.json}` (config, seed, git commit).
- `tests/test_m2_pipeline.py`: 24 synthetic tests, including an end-to-end run that fails if any test CSV is opened.
**Decisions (and why):**
- `metrics.py` left untouched (frozen); aggregation lives in a new module.
- Only the 5 stored CV folds inside `holdout_train` are used. No test data is read.
- DEFAULT – pending team validation: fixed default hyperparameters for all models (LR C=1; LightGBM 300 trees, lr 0.05; MLP 1x256, early stopping). Equal-effort tuning comes next.
- Results CSVs are not committed yet: numbers are provisional (pending the patient-grouping decision and tuning).
**Results / numbers (with config and seed):** `configs/baseline_cv.yaml`, seed 42, 5-fold patient-level CV in holdout_train, mean +- std over folds. PROVISIONAL.

| Pair | Model | AUROC | AUPRC | Sens@Spec90 | ECE | Brier |
|---|---|---|---|---|---|---|
| S. aureus / Oxacillin | LR | 0.829 +- 0.045 | 0.675 +- 0.076 | 0.616 +- 0.067 | 0.107 +- 0.010 | 0.119 +- 0.005 |
| S. aureus / Oxacillin | LightGBM | 0.869 +- 0.055 | 0.772 +- 0.078 | 0.689 +- 0.086 | 0.097 +- 0.008 | 0.096 +- 0.006 |
| S. aureus / Oxacillin | MLP | 0.832 +- 0.054 | 0.688 +- 0.086 | 0.608 +- 0.079 | 0.100 +- 0.014 | 0.113 +- 0.006 |
| E. coli / Ceftriaxone | LR | 0.802 +- 0.023 | 0.612 +- 0.064 | 0.544 +- 0.061 | 0.147 +- 0.021 | 0.155 +- 0.021 |
| E. coli / Ceftriaxone | LightGBM | 0.874 +- 0.025 | 0.773 +- 0.041 | 0.688 +- 0.064 | 0.102 +- 0.032 | 0.108 +- 0.028 |
| E. coli / Ceftriaxone | MLP | 0.818 +- 0.015 | 0.661 +- 0.072 | 0.576 +- 0.048 | 0.105 +- 0.010 | 0.129 +- 0.013 |
| K. pneumoniae / Ceftriaxone | LR | 0.731 +- 0.040 | 0.457 +- 0.070 | 0.472 +- 0.105 | 0.109 +- 0.024 | 0.121 +- 0.024 |
| K. pneumoniae / Ceftriaxone | LightGBM | 0.782 +- 0.051 | 0.586 +- 0.045 | 0.542 +- 0.079 | 0.106 +- 0.028 | 0.104 +- 0.026 |
| K. pneumoniae / Ceftriaxone | MLP | 0.713 +- 0.053 | 0.421 +- 0.087 | 0.419 +- 0.055 | 0.116 +- 0.013 | 0.123 +- 0.017 |

- Runtime: ~23 min for the whole config on a laptop (first run includes reading ~11k spectrum files; later runs use the cache).
**Problems / open questions:**
- CV AUROCs look higher than what Weis et al. 2022 report for these pairs (to be checked against the paper). Not like-for-like (CV validation vs held-out test, different label filtering), and the residual cross-year patient overlap in the CV folds could inflate them. Do not report these numbers until the grouping decision is made.
- ECE ~0.10-0.15: untuned models are poorly calibrated (relevant for M5).
- `paths.binned_csv()` (PR #1) points to a non-existent file layout; M2 uses `data.binned_spectrum_path` instead.
**Files, branches and PRs touched:**
- Branch `feat/m2-eval-pipeline` (stacked on `feat/m1-frozen-splits`): new `src/amr_maldi/{data,evaluation,run}.py`, `src/amr_maldi/models/__init__.py`, `configs/baseline_cv.yaml`, `tests/test_m2_pipeline.py`; updated `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- Add equal-effort hyperparameter tuning (inner CV inside each training fold) for the three baselines, then compare with Weis et al. 2022.

---

### 2026-11-30 · Alfredo · Session 5 · Milestone: M1 (PR 1/2, path fix)
**Session goal:** Fix `paths.binned_csv()`, which pointed to a non-existent file.
**What was done:**
- Replaced `binned_csv(year)` (`binned_6000/{year}/{year}_binned_6000.csv`, which does not exist) with `binned_spectrum(code, year, site)` -> `binned_6000/{year}/{code}.txt`, the real DRIAMS layout (one file per spectrum, 6000 bins). Nothing else used the old function.
- Regression test `test_binned_spectrum_path` plus a missing-file test.
**Decisions (and why):**
- Removed the wrong helper instead of keeping a broken alias.
**Results / numbers (with config and seed):**
- 48 tests pass on this branch.
**Problems / open questions:**
- None.
**Files, branches and PRs touched:**
- Branch `feat/m1-data-foundations` (PR #1): `src/amr_maldi/paths.py`, `tests/test_paths.py`, `docs/BITACORA.md`. Merged forward into PR #2 and the M2 branch.
**Concrete next step:**
- Merge this fix forward into the stacked branches.

---

### 2026-11-30 · Alfredo · Session 6 · Milestone: M1 (rules)
**Session goal:** Resolve the conflict between the CONTRIBUTING.md test-set rule and the anti-leakage tests.
**What was done:**
- CONTRIBUTING.md: the frozen test CSVs may be read by structural integrity tests (hashes, columns, zero overlap with train, year checks) using only `code`/`group`/`year`/`site`. They still must never be used to train, tune, select or evaluate a model outside the final evaluation script. The rule also covers the DRIAMS-B/C/D external partitions. Requested by Alfredo.
**Decisions (and why):**
- The anti-leakage tests need the test codes/groups to prove zero overlap; they never see labels (test CSVs have no label column).
**Results / numbers (with config and seed):**
- None.
**Problems / open questions:**
- Teammates should confirm this rule when reviewing PR #2.
**Files, branches and PRs touched:**
- Branch `feat/m1-frozen-splits` (PR #2): `CONTRIBUTING.md`, `docs/BITACORA.md`.
**Concrete next step:**
- Hospital (external) splits for DRIAMS-B/C/D.

---

### 2026-11-30 · Alfredo · Session 7 · Milestone: M4 (external test sets)
**Session goal:** Build frozen external test partitions from DRIAMS-B/C/D for the cross-hospital study.
**What was done:**
- Checked the extracted data (2018 only; binned_6000, preprocessed, id; no raw, no `*_strat.csv`). B: 2,386 binned files vs 5,897 clean rows (all files have a row). C: 4,737 files vs 4,696 rows (41 files without a row, ignored). D: 10,436 files and rows. No duplicated codes.
- `src/amr_maldi/external.py`: `labelled_site_spectra` (same label rules as A, exact species match, only rows with a binned file), `external_test_codes` (uses `splits.hospital_split`, rejects codes shared with A), `label_summary` (R/S counts, low-power flag at < 30 R), `save_external_split`, `record_unavailable`.
- `scripts/generate_external_splits.py` wrote `data/splits/{pair}/external/{B,C,D}_test.csv` (code/site/year, no labels) + `metadata.json` with hashes. The script refuses to overwrite existing external splits.
- `tests/test_external.py`: 8 unit tests + structural anti-leakage tests (hashes, no labels, zero code overlap with every A partition and across sites, low-power flag consistent).
- Documented in `data/README.md`.
**Decisions (and why):**
- B/C/D are a frozen external test set: no training, tuning, normalisation or bin selection with them. Only label counts were inspected (to assess statistical power), as requested by Alfredo.
- No patient_no in B/C/D: no grouping possible; uncertainty will be a spectrum-level bootstrap (may underestimate variance).
- Training source for cross-hospital = A `holdout_train` (keeps A's internal test untouched for the in-distribution comparison).
- S. aureus/Oxacillin is not available at D: DRIAMS-D has no oxacillin, cefoxitin or cefoxitin-screen results for S. aureus. Not replaced by a proxy (would be a new labelling rule; needs team decision).
**Results / numbers (with config and seed):** labelled spectra with a binned file, R / S:
- S. aureus/Oxacillin: B 21/325 (LOW POWER), C 41/697, D not available.
- E. coli/Ceftriaxone: B 45/168, C 151/765, D 198/1796.
- K. pneumoniae/Ceftriaxone: B 18/134 (LOW POWER), C 55/311, D 123/2028.
- Observation (labels only): MRSA prevalence at B/C (~6%) is much lower than at A (~19%), i.e. label shift across hospitals; relevant for AUPRC and calibration in M4/M5.
**Problems / open questions:**
- C S. aureus has 41 R: above the threshold but still wide intervals.
- No patient grouping at B/C/D.
**Files, branches and PRs touched:**
- Branch `feat/m4-external-splits` (stacked on `feat/m2-eval-pipeline`): `src/amr_maldi/external.py`, `scripts/generate_external_splits.py`, `tests/test_external.py`, `data/splits/*/external/`, `data/README.md`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- Equal-effort hyperparameter tuning for the baselines (M2), then M3 methods, then M4 development runs.

---

### 2026-12-01 · Alfredo · Session 8 · Milestone: M2 (equal-effort tuning)
**Session goal:** Tune LR, LightGBM and MLP with the same budget, nested inside the CV training folds.
**What was done:**
- `src/amr_maldi/tuning.py`: seeded random search (`sample_configs`), one patient-grouped stratified inner split (`inner_split`), selection by inner AUPRC and refit on the whole outer training fold (`tune_and_cross_validate`). The outer validation fold is never seen during selection.
- `run.py`: a model spec with a `space` block is tuned; without it, plain CV as before.
- `configs/baseline_tuned.yaml`: `n_iter: 8`, `inner_splits: 5` (one inner fold, ~20% of the outer training patients), seed 42. Same budget for every method.
- `tests/test_tuning.py`.
**Decisions (and why):**
- Random search with a fixed number of configurations per method = equal tuning effort, independent of the size of each grid.
- One inner split (not full inner CV) to keep the run under a few hours on CPU; documented as a limitation.
**Results / numbers (with config and seed):** `configs/baseline_tuned.yaml`, seed 42, 5 outer folds over `holdout_train`, mean +- std over folds (runtime ~3 h 15 min on 16 CPUs):

| Pair | Model | AUROC | AUPRC | Sens@Spec90 | ECE | Brier |
|---|---|---|---|---|---|---|
| S. aureus / Oxacillin | LR | 0.844 +- 0.056 | 0.696 +- 0.090 | 0.636 +- 0.079 | 0.080 +- 0.034 | 0.110 +- 0.015 |
|  | LightGBM | 0.865 +- 0.052 | 0.767 +- 0.075 | 0.692 +- 0.075 | 0.085 +- 0.022 | 0.095 +- 0.010 |
|  | MLP | 0.822 +- 0.045 | 0.674 +- 0.076 | 0.611 +- 0.053 | 0.093 +- 0.013 | 0.109 +- 0.006 |
| E. coli / Ceftriaxone | LR | 0.834 +- 0.030 | 0.685 +- 0.056 | 0.612 +- 0.070 | 0.082 +- 0.021 | 0.120 +- 0.022 |
|  | LightGBM | 0.875 +- 0.032 | 0.777 +- 0.042 | 0.689 +- 0.064 | 0.114 +- 0.033 | 0.114 +- 0.031 |
|  | MLP | 0.822 +- 0.038 | 0.672 +- 0.069 | 0.596 +- 0.060 | 0.106 +- 0.026 | 0.125 +- 0.024 |
| K. pneumoniae / Ceftriaxone | LR | 0.767 +- 0.060 | 0.519 +- 0.109 | 0.536 +- 0.072 | 0.066 +- 0.018 | 0.106 +- 0.026 |
|  | LightGBM | 0.795 +- 0.051 | 0.604 +- 0.039 | 0.576 +- 0.073 | 0.099 +- 0.039 | 0.102 +- 0.029 |
|  | MLP | 0.734 +- 0.031 | 0.465 +- 0.065 | 0.451 +- 0.082 | 0.107 +- 0.023 | 0.114 +- 0.025 |

- Versus the untuned defaults (Session 4): LR gains the most (AUROC +0.015 to +0.036, ECE drops to 0.07-0.08); LightGBM barely changes (its defaults were already good); MLP +0.004 to +0.021 except S. aureus (-0.010, within noise).
- LightGBM stays the best baseline on all three pairs.
**Problems / open questions:**
- The selected LR `C` varies by four orders of magnitude across folds (1.7e-4 to 7): the inner AUPRC surface is flat/noisy with a single inner split. Several folds pick values close to the lower bound (1e-4); widening the range (e.g. to 1e-6) is a candidate for the next tuning round.
- `inner_splits: 5` means one inner fold of a 5-way split (~20% of the outer training patients), not 5-fold inner CV (comment added in the YAML).
- The MLP's `early_stopping` holds out a random 10% of spectra inside each fit, not grouped by patient. Training-only (no outer/test leakage), but it may delay stopping; pre-existing from `baseline_cv.yaml`.
- Single seed (42); spread is over the 5 outer folds. LightGBM vs LR margins on S. aureus are within one std.
- `models.build_model` now lets config params override defaults such as `max_iter`/`random_state` (previously a duplicate keyword raised); existing configs behave the same.
- Our numbers look higher than those reported by Weis et al. 2022 for the same pairs; the comparison (different splits, years and preprocessing) still has to be checked against the paper before claiming anything.
**Files, branches and PRs touched:**
- Branch `feat/m2-tuning` (stacked on `feat/m4-external-splits`): `src/amr_maldi/tuning.py`, `src/amr_maldi/run.py`, `configs/baseline_tuned.yaml`, `tests/test_tuning.py`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- M3 methods with the same tuning budget; comparison with Weis 2022.

---

### 2026-12-01 · Alfredo · Session 9 · Milestone: M3 (additional methods)
**Session goal:** Add two methods motivated by the problem and run them with exactly the same tuning budget and protocol as the baselines.
**What was done:**
- `src/amr_maldi/models/cnn.py`: `CNN1DClassifier`, a small 1D-CNN (three conv layers with batch norm and max pooling, adaptive max pooling to 16 positions, linear head) with an sklearn-like API; per-bin standardisation fitted on the training rows; early stopping on a seeded 10% split of the training rows.
- `src/amr_maldi/models/pike.py`: `HeatSmoother` + `build_pike_gp`, a PIKE-style GP classifier: Gaussian smoothing with variance 2t (equivalent to PIKE heat diffusion on a regular bin grid), L2 normalisation, `GaussianProcessClassifier` with a fixed scaled linear kernel (`t` and `amplitude` are tuned, not optimised by marginal likelihood).
- Both registered in `models.MODELS`; `configs/m3_tuned.yaml` uses the same `tuning` block as `baseline_tuned.yaml` (8 random configurations, one patient-grouped inner split, selection by inner AUPRC). `tests/test_m3_models.py`.
**Decisions (and why):**
- PIKE-style GP: designed for MALDI-TOF (Weis et al. 2020); heat diffusion makes similarity tolerant to small m/z shifts between instruments and periods (RQ-c), and a GP gives probabilistic outputs relevant to calibration/abstention (RQ-d). Implemented on binned spectra, not peak lists, so it is "PIKE-style", not the original peak-based kernel.
- 1D-CNN: convolutions learn local peak patterns with some translation tolerance, the deep-learning counterpart to the hand-designed diffusion; tests whether learned features beat binned features with ~2-3k spectra per pair.
- Same budget as the baselines (fair comparison rule); no extra tuning for the new methods.
**Results / numbers (with config and seed):** `configs/m3_tuned.yaml`, seed 42, 5 outer folds over `holdout_train`, mean +- std (runtime ~3 h on 16 CPUs):

| Pair | Model | AUROC | AUPRC | Sens@Spec90 | ECE | Brier |
|---|---|---|---|---|---|---|
| S. aureus / Oxacillin | PIKE-GP | 0.876 +- 0.045 | 0.762 +- 0.068 | 0.723 +- 0.055 | 0.060 +- 0.038 | 0.089 +- 0.009 |
|  | 1D-CNN | 0.784 +- 0.042 | 0.598 +- 0.056 | 0.511 +- 0.049 | 0.061 +- 0.017 | 0.117 +- 0.013 |
| E. coli / Ceftriaxone | PIKE-GP | 0.852 +- 0.029 | 0.743 +- 0.034 | 0.644 +- 0.061 | 0.052 +- 0.020 | 0.102 +- 0.020 |
|  | 1D-CNN | 0.753 +- 0.029 | 0.616 +- 0.057 | 0.529 +- 0.046 | 0.056 +- 0.014 | 0.124 +- 0.023 |
| K. pneumoniae / Ceftriaxone | PIKE-GP | 0.791 +- 0.072 | 0.612 +- 0.061 | 0.575 +- 0.077 | 0.069 +- 0.013 | 0.093 +- 0.021 |
|  | 1D-CNN | 0.713 +- 0.037 | 0.448 +- 0.067 | 0.398 +- 0.048 | 0.059 +- 0.015 | 0.109 +- 0.021 |

- PIKE-GP is on par with tuned LightGBM (Session 8) in discrimination (AUROC +0.011 / -0.023 / -0.004 for S. aureus / E. coli / K. pneumoniae, all within one std) and better calibrated (ECE 0.05-0.07 vs 0.09-0.11; best Brier on all pairs).
- The 1D-CNN is the weakest method on every pair (AUROC 0.08-0.12 below LightGBM).
**Problems / open questions:**
- The CNN picks the largest width (16 channels) in 13/15 folds: the search space may cap its capacity. Widening it would break the equal-budget comparison unless done for all methods; left as is and noted.
- PIKE `t` is mostly 0.8-3.5 bins (up to 16 for K. pneumoniae): little smoothing is preferred in-distribution; the shift-robustness hypothesis has to be tested in M4, not assumed.
- `inner_splits: 5` comment added to `m3_tuned.yaml` (same meaning as in `baseline_tuned.yaml`).
**Files, branches and PRs touched:**
- Branch `feat/m3-cnn-pike` (stacked on `feat/m2-tuning`): `src/amr_maldi/models/{__init__,cnn,pike}.py`, `src/amr_maldi/run.py`, `configs/m3_tuned.yaml`, `tests/test_m3_models.py`, `tests/test_m2_pipeline.py`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- M4 temporal development experiment (2015-2016 -> 2017) for all five methods.

---

### 2026-12-01 · Alfredo · Session 10 · Milestone: M4 (temporal development experiment, final evaluation prepared)
**Session goal:** Measure what is lost when data move forward in time, using development data only, and prepare (not run) the final evaluation on the frozen 2018 temporal test and on DRIAMS-B/C/D.
**What was done:**
- `evaluation.py`: `bootstrap_metrics` (patient-level bootstrap when groups are given, spectrum-level otherwise; single-class resamples skipped) and `summarize_bootstrap` (point value + std + 2.5/97.5% percentiles).
- `tuning.py`: `select_and_fit` factored out of `tune_and_cross_validate` (behaviour-preserving; same `seed + i` per fold) so the temporal and final experiments reuse the exact same tuning protocol.
- `src/amr_maldi/generalisation.py`: development experiment on `temporal_train` restricted to `holdout_train` codes (A's internal hold-out test never touched). Train = 2015-2016 minus an in-time patient hold-out (one stratified grouped fold, ~20%); the same tuned model is scored in-time (held-out 2015-2016 patients) and out-of-time (2017). Degradation = out-of-time minus in-time with bootstrap intervals. `configs/m4_temporal_dev.yaml` (methods, spaces and budget identical to `baseline_tuned` + `m3_tuned`, enforced by a test).
- `src/amr_maldi/final_eval.py` + `scripts/final_evaluation.py`: final evaluation (train on all of `temporal_train` -> 2018 temporal test; train on A `holdout_train` -> B/C/D with spectrum-level bootstrap and the low-power flag). Every function that reads a frozen test file raises `PermissionError` unless called with `confirm=True`, and the script refuses to run without `--confirm-final-evaluation`. `configs/m4_final.yaml`. **Not run.**
- `tests/test_m4.py`: synthetic fake-project tests only (bootstrap, grouped disjointness, delta definition, the dev experiment never opens a file with "test" in its name, final evaluation refuses without confirmation, end-to-end on synthetic data).
**Decisions (and why):**
- The development experiment uses 2017 as the out-of-time year so that method choices and the analysis of "what is lost" are made without touching the frozen 2018 test.
- In-time and out-of-time are scored by the same fitted model, so the delta isolates the time shift (not training-set differences).
- The final evaluation is gated in code, not only by convention: it requires Alfredo's explicit go-ahead.
**Results / numbers (with config and seed):** `configs/m4_temporal_dev.yaml`, seed 42, 1000 bootstrap resamples. Train n = 736 / 940 / 534 spectra (S. aureus / E. coli / K. pneumoniae); in-time n = 184 / 235 / 133; out-of-time (2017) n = 1159 / 1697 / 986. Delta AUROC (out-of-time minus in-time) [95% CI]:

| Pair | LR | LightGBM | MLP | PIKE-GP | 1D-CNN |
|---|---|---|---|---|---|
| S. aureus / Oxacillin | -0.020 [-0.118, 0.068] | -0.024 [-0.143, 0.107] | +0.028 [-0.102, 0.149] | -0.030 [-0.106, 0.048] | -0.050 [-0.158, 0.064] |
| E. coli / Ceftriaxone | -0.056 [-0.137, 0.032] | -0.018 [-0.114, 0.082] | -0.050 [-0.136, 0.045] | -0.071 [-0.145, 0.017] | -0.028 [-0.134, 0.079] |
| K. pneumoniae / Ceftriaxone | +0.002 [-0.167, 0.130] | -0.002 [-0.142, 0.133] | -0.116 [-0.231, 0.033] | -0.059 [-0.234, 0.065] | +0.075 [-0.144, 0.233] |

- Out-of-time AUROC (2017), S. aureus / E. coli / K. pneumoniae: PIKE-GP 0.870 / 0.807 / 0.765; LightGBM 0.787 / 0.829 / 0.712; LR 0.856 / 0.773 / 0.770; MLP 0.802 / 0.712 / 0.662; CNN 0.670 / 0.620 / 0.654.
- AUROC drops in 12 of 15 method-pair combinations, but **every 95% CI includes 0**: with ~130-235 in-time spectra the experiment cannot detect drops much below ~0.1.
- Delta AUPRC is negative in 14/15 cases (e.g. E. coli PIKE-GP -0.138 [-0.265, 0.013]), but AUPRC depends on prevalence, which falls over time in the development data: S. aureus 23% (2016) -> 20% (2017), E. coli 26% -> 22%, K. pneumoniae 19% -> 13%. Part of the AUPRC loss is label shift, not worse ranking.
- With less training data (2015-2016 only), PIKE-GP has the best out-of-time AUROC on S. aureus and is competitive on the others; the CNN stays the weakest. PIKE-GP ECE rises to ~0.2 here (vs 0.05-0.07 in CV): its calibration is not stable with a smaller training set / under shift (input for M5).
**Problems / open questions:**
- Low power of the in-time hold-out; a repeated-split design (several seeds) would narrow the intervals.
- Cross-year patients: groups are year-specific `patient_no`, so a patient seen in 2015-2016 and again in 2017 is not detected. Spectra in the evaluation sets whose numeric patient base also appears in training: 2017 out-of-time 105/1159 (S. aureus), 108/1697 (E. coli), 85/986 (K. pneumoniae); in-time 0/184, 4/235, 0/133. If these are the same patients, out-of-time scores are inflated and the measured drop is biased towards zero. Depends on the pending cross-year grouping decision.
- In the output CSV, the delta row now has `n` empty and `n_boot_pairs` = number of paired bootstrap resamples (the run above wrote 1000 into `n`).
- The delta CI combines independent in-time and out-of-time resamples (unpaired), which is correct for two disjoint evaluation sets.
- The tuned-baseline CV run (Session 8) was launched from this branch (commit `942b992`), after the `select_and_fit` refactor; behaviour is identical.
- The final evaluation (2018 temporal test and B/C/D) needs Alfredo's explicit go-ahead. Pending team decisions (cross-year patient grouping, INTRINSIC_RESISTANCE, S. aureus proxy at D) should be settled first because they change the training data.
**Files, branches and PRs touched:**
- Branch `feat/m4-generalisation` (stacked on `feat/m3-cnn-pike`): `src/amr_maldi/{evaluation,tuning,generalisation,final_eval}.py`, `scripts/final_evaluation.py`, `configs/m4_{temporal_dev,final}.yaml`, `tests/test_m4.py`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- Team review of the stacked PRs; then, only with Alfredo's go-ahead, `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode temporal --confirm-final-evaluation` (and `--mode external`). Meanwhile M5 (calibration/abstention) can start on CV predictions.

---

### 2026-12-06 · Javier · Session 11 · Milestone(s): M1, M2, M5 (fixes before rerunning)
**Session goal:** Fix the issues found in the review of `feat/m4-generalisation` that can be developed without DRIAMS data: cross-year patient leakage, intrinsic resistance list, per-sample predictions, stratified seeded CV, comparison with Weis 2022.
**What was done:**
- `splits.py`: `patient_base()` (numeric base of `patient_no`) and `stratified_group_cv_on_train()` (seeded `StratifiedGroupKFold`, global indices). Existing functions unchanged.
- `scripts/generate_splits.py`: groups by `patient_base`, CV folds with `stratified_group_cv_on_train(seed=42)`; metadata `group_def` updated. New end-to-end test on a synthetic id table with patients across years (`tests/test_generate_splits.py`).
- `tests/test_splits_real.py::test_zero_patient_base_overlap`: xfail on the current splits (old grouping), enforced once they are regenerated.
- `labels.py`: `INTRINSIC_RESISTANCE` rebuilt from EUCAST expected resistant phenotypes. Removed E. coli / ampicillin (not intrinsic); added K. pneumoniae / ampicillin(-amoxicillin), ticarcillin and a few others. The three project pairs are not affected (test).
- Per-sample predictions: `cross_validate` and `tune_and_cross_validate` can return out-of-fold predictions; `run.py` writes `cv_predictions.csv` (species, drug, model, code, group, year, fold, y_true, y_prob). `generalisation.py` writes `temporal_dev_predictions.csv`; `final_eval.py` / `scripts/final_evaluation.py` write `final_<mode>_predictions.csv` (still gated).
- `generalisation.temporal_dev_split`: train-year rows of patients that come back in the out-of-time year are now dropped from the training pool (found in self-review: with patient bases as groups the old code raised on any cross-year patient).
- `configs/weis2022_reference.yaml` + `src/amr_maldi/weis_comparison.py` + `scripts/weis_comparison.py`: comparison table ours vs Weis 2022 (AUROC/AUPRC mean +- std, diff, training prevalence), CSV + Markdown.
**Decisions (and why):**
- Group by numeric patient base (conservative): if two `patient_no` with the same base are the same person, not grouping them leaks; if they are not, grouping only costs a little randomness. Assumes the base is a patient identifier within DRIAMS-A; to be confirmed against the DRIAMS documentation.
- The hold-out test stays a seeded, stratified, patient-grouped 80/20 split (`stratified_group_holdout`, seed 42), matching Weis et al. (80/20 stratified by class and patient case).
- Weis reference values are those of the bioRxiv v2 preprint (Fig. 2/main text), consistent with the abstract of the published article (0.80 / 0.74 / 0.74); flagged to double-check against the published Fig. 2 before the poster.
**Results / numbers (with config and seed):**
- None with real data (DRIAMS not available on this machine). `make check` green (185 passed, 3 xfailed). Committed splits (group column only): 47 / 29 / 40 numeric patient bases shared between holdout train and test, and 66 / 45 / 72 between temporal train and the 2018 test (E. coli / K. pneumoniae / S. aureus).
**Problems / open questions:**
- The committed splits and every result in Sessions 7-10 use the old grouping. They must be regenerated and rerun (team agreement required, see CONTRIBUTING.md).
**Files, branches and PRs touched:**
- Branch `fix/patient-grouping-and-predictions` (from `feat/m4-generalisation`), not pushed.
**Concrete next step:**
- With DRIAMS data: `python scripts/generate_splits.py` and `python scripts/generate_external_splits.py` if needed; `make check` (the xfail must turn into a pass); rerun `configs/baseline_tuned.yaml`, `configs/m3_tuned.yaml`, `configs/m4_temporal_dev.yaml`; then `python scripts/weis_comparison.py --summary results/baseline_tuned/cv_summary.csv results/m3_tuned/cv_summary.csv`.

---

### 2026-12-06 · Javier · Session 12 · Milestone(s): M2-M6 (tooling)
**Session goal:** Reduced-compute option allowed by the project statement, and a synthetic smoke test so every command can be checked before DRIAMS is available.
**What was done:**
- `src/amr_maldi/budget.py`: optional `budget:` block in any config (`train_fraction`, `max_epochs`, `n_iter`). `apply_budget` caps cnn1d `max_epochs` and mlp `max_iter` and overrides `tuning.n_iter` for every model at once; `subsample_train` keeps a seeded fraction of training patients (whole patients). Wired into `run.py`, `generalisation.py` and `final_eval.py`; evaluation sets are never reduced.
- `src/amr_maldi/synthetic.py` + `scripts/smoke_synthetic.py`: fake DRIAMS-A/B/C/D tree with known structure (resistance peaks, S. aureus peak at bin 138 = m/z ~2415, a year "batch" peak, a 2-bin m/z shift at B/C/D). The smoke script runs the real split scripts into a temporary folder and the M2/M4-dev runners with a tiny budget.
**Decisions (and why):**
- The statement (section 2, "Adapt to your hardware") allows smaller models, fewer epochs or a subset of the data if stated explicitly and applied to every compared method. The budget lives in the config, so it is saved in `run_info.json` and applies to all methods by construction.
- Only training data are reduced; validation/test sets keep their size so metrics stay comparable.
**Results / numbers (with config and seed):**
- None with real data. Synthetic smoke run (`python scripts/smoke_synthetic.py --out /tmp/smoke`): ~45 s, numbers meaningless.
**Problems / open questions:**
- If a budget is used for the poster, state it on the poster and in `docs/REPRODUCE.md`.
**Files, branches and PRs touched:**
- Branch `feat/compute-budget` (from `fix/patient-grouping-and-predictions`).
**Concrete next step:**
- M5 calibration/abstention on the saved predictions.

---

### 2026-12-06 · Javier · Session 13 · Milestone(s): M5 (RQ-d)
**Session goal:** Code for calibration, recalibration and abstention, ready to run once the predictions exist.
**What was done:**
- `src/amr_maldi/calibration.py`: Platt, temperature and isotonic recalibrators; `crossfit_calibrate` (calibrator fitted on other patients only); reliability table with Clopper-Pearson CIs; calibration slope/intercept.
- `src/amr_maldi/selective.py`: risk-coverage curve and AURC; asymmetric abstention policy (`fit_abstention_thresholds`: largest coverage such that false-susceptible and false-resistant rates among calls stay under their limits) and `apply_abstention` (coverage, patients with an early call, observed error rates).
- `src/amr_maldi/trust.py` + `configs/m5_trust.yaml`: runner over saved predictions. CV: per outer fold, calibrators/thresholds fitted on half of the validation patients and applied to the other half; mean +- std over folds. Temporal dev: fitted on the in-time hold-out, applied unchanged to 2017 (out-of-time), patient bootstrap. Refuses predictions from test sets. Figures: reliability diagrams and risk-coverage curves.
- `scripts/smoke_synthetic.py` now also runs M5.
**Decisions (and why):**
- Calibrators and thresholds are never fitted on the patients they are evaluated on (leakage otherwise).
- Errors are asymmetric: a false "susceptible" call can mean ineffective therapy, so its limit is stricter (2-5%) than for false "resistant" (10-20%). Limits are in the config and can be changed by the team.
- `metrics.py` is unchanged; calibration slope lives in `calibration.py`.
**Results / numbers (with config and seed):**
- None with real data. Synthetic smoke run only.
**Problems / open questions:**
- The in-time hold-out is small (~130-235 spectra): isotonic may overfit there; Platt/temperature are the safer choice. Report all four.
- Final-test calibration would need a calibrator fitted on development predictions of the final model; not implemented yet.
**Files, branches and PRs touched:**
- Branch `feat/m5-calibration-abstention` (from `feat/compute-budget`).
**Concrete next step:**
- With data: run baseline_tuned, m3_tuned, m4_temporal_dev, then `python -m amr_maldi.trust --config configs/m5_trust.yaml`.

---

### 2026-12-06 · Javier · Session 14 · Milestone(s): M4 (RQ-c, adaptation)
**Session goal:** Second half of RQ-c: can simple domain adaptation or fine-tuning with a few target spectra recover the lost performance?
**What was done:**
- `src/amr_maldi/adaptation.py` + `configs/m4_adaptation.yaml`: adaptation curves (metric vs number of labelled target spectra) for five strategies applied identically to every model with fixed hyper-parameters: `source_only`, `align_means` (unsupervised mean alignment with unlabelled target spectra), `recalibrate` (Platt on k target spectra), `pooled` (retrain on source + k target spectra up-weighted x5, model-agnostic fine-tuning) and `target_only`. Per repeat, the target is split by patient into a fixed evaluation half and an ordered adaptation pool (nested sizes, both classes early). Mean +- std over repeats; figures per pair/target/model.
- Two modes: `temporal` (development: source 2015-2016 pool of the M4 dev split, target 2017; no test data) and `hospital` (source A holdout_train, target B/C/D), gated with `--confirm-final-evaluation` like `final_eval.py`.
**Decisions (and why):**
- No re-tuning per size: same fixed hyper-parameters for every strategy and size (fair, cheap). The config values are placeholders to be replaced by the most frequently selected values from the tuned runs.
- Hospital mode uses part of the frozen external test set for adaptation; the zero-shot `final_external` result stays the official B/C/D number, and adaptation numbers are reported on the remaining half only.
- B/C/D have no patient id: every spectrum is its own group there.
**Results / numbers (with config and seed):**
- None with real data. Synthetic smoke run only (the fake 2-bin m/z shift at B/C/D breaks the source model, and labelled target spectra recover it, as designed).
**Problems / open questions:**
- `recalibrate` is monotone, but if the source model ranks the target backwards, Platt can learn a negative slope and "flip" it, so its AUROC can change. Mention it if it happens.
- Hospital mode needs Alfredo's go-ahead (frozen test data).
**Files, branches and PRs touched:**
- Branch `feat/m4-adaptation` (from `feat/m5-calibration-abstention`).
**Concrete next step:**
- With data: `python -m amr_maldi.adaptation --config configs/m4_adaptation.yaml` (temporal). Hospital mode only with the team's go-ahead.

---

### 2026-12-06 · Javier · Session 15 · Milestone(s): M6 (interpretability)
**Session goal:** Code for >= 2 complementary, validated interpretability analyses, runnable as soon as the data are available.
**What was done:**
- `src/amr_maldi/interpret.py`: L1-LR coefficients; LightGBM TreeSHAP via `booster_.predict(pred_contrib=True)` (same algorithm as `shap`, no extra dependency); top-k overlap with m/z tolerance; patient-level label permutation; univariate check of a known peak; m/z shift of spectra; performance and local-explanation stability under shifts; shortcut probe (patient-grouped CV AUROC for year/site).
- `src/amr_maldi/interpret_run.py` + `configs/m6_interpret.yaml`: per pair and stored CV fold, importance maps with real and permuted labels (sanity check), agreement across folds and between LR and LightGBM, rank of the m/z 2415 bins (S. aureus = positive case, E. coli / K. pneumoniae = negative controls), AUROC of every model on validation spectra shifted by -18..+18 Da, and the year shortcut on the temporal development frame. Hospital shortcut (A vs B/C/D) is gated (`--site-shortcut --confirm-final-evaluation`; reads external spectra, never their labels).
- `budget.n_iter` is now ignored for configs without a `tuning` section (fixed-parameter runners).
- Smoke script runs every runner (M2, M4-dev, M5, M4 adaptation, M6) on synthetic data (~3.5 min).
**Decisions (and why):**
- Shortcut probes: LightGBM and LR. On synthetic data a strongly regularised standardised LR missed an obvious year peak (AUROC 0.50) that LightGBM found (1.00): a weak probe gives false reassurance, so the conclusion should follow the strongest probe.
- Sanity check uses permutation at patient level (keeps the patient structure).
- Explanation stability: cosine between a spectrum's SHAP vector and that of its shifted copy shifted back; ~1 means the explanation follows the peaks, ~0 means it is tied to fixed bins (LightGBM on synthetic data: 0).
**Results / numbers (with config and seed):**
- None with real data. Synthetic: both methods rank the planted m/z 2415 bin first for S. aureus (permuted labels: rank ~170-580); permuted-label models have AUROC ~0.5; LR and LightGBM collapse under a 2-bin shift while PIKE-GP is unaffected (as designed in the fake data).
**Problems / open questions:**
- Fixed hyper-parameters in `m6_interpret.yaml` and `m4_adaptation.yaml` are placeholders: replace them with the most frequently selected tuned values before the final runs.
**Files, branches and PRs touched:**
- Branch `feat/m6-interpretability` (from `feat/m4-adaptation`).
**Concrete next step:**
- With DRIAMS: see "Exact next step" in MILESTONES.md for the full order of commands.

---

### 2026-12-06 · Alfredo · Session 16 · Milestone(s): M1 (splits regenerated with patient-base grouping)
**Session goal:** Merge the stacked PRs #1-#7, review Javier's fixes (Sessions 11-15), measure the patient-base assumption on the real id tables, and regenerate the frozen splits with the new grouping.
**What was done:**
- PRs #1-#7 merged into `main` in order with merge commits (each retargeted to `main`, CI rerun and green before merging). Authorised explicitly by Alfredo.
- Reviewed the diff `feat/m4-generalisation..feat/m6-interpretability` (splits, labels, run/tuning/evaluation/generalisation/final_eval, budget, trust/adaptation/interpret_run gating). No blocking error found; notes below.
- Measured `patient_no` on `DRIAMS-A/id/{2015..2018}/*_strat.csv` (111,257 rows).
- `make check` equivalent (`ruff check .`, `ruff format --check .`, `pytest -q`; `make` is not installed on this Windows machine) with `MLSALUD_DATA_DIR=D:\DRIAMS`, `OMP_NUM_THREADS=1` before regenerating: 226 passed, 3 xfailed.
- `python scripts/generate_splits.py` (seed 42) on branch `fix/regenerate-splits-patient-base` (from `feat/m6-interpretability`). Only the 45 A-split files changed; `external/` untouched (`generate_external_splits.py` not run, as agreed; the external test sets do not depend on the A grouping). `data/README.md` updated with exact counts.
**Decisions (and why):**
- Regenerate now: Alfredo agreed and Javier's code was ready; the measurements below support the patient-base grouping.
- Resistant counts of the test partitions are not reported: their CSVs carry no labels and reading labels from the id tables for test codes would be looking at the test set.
**Results / numbers (with config and seed):**
- id tables: 0 NaN `patient_no`; 27,604 rows (25%) are `nan_{year}_{species}` (no patient number), but **none of them is in the three labelled pairs**. 0 rows whose year in `patient_no` differs from the file year; 0 rows whose species in `patient_no` differs from the species column. Bases are integers 1-37,325 without leading zeros.
- Bases in more than one year: 2,858 / 20,871 overall (13.7%); S. aureus 155 (6.4% of bases, 19.9% of spectra), E. coli 159 (6.1%, 15.6%), K. pneumoniae 88 (6.0%, 18.7%). Most overlaps are between adjacent years (S. aureus 2016-2017: 86, 2017-2018: 73).
- Same base with different species: 8,787 bases (42%); 8,864 (year, base) pairs have more than one species in the same year. Plausible (one patient, several isolates), and irrelevant for single-pair models because grouping is applied within one pair.
- Plausibility of "same base = same patient": among labelled bases seen in consecutive years, the resistance label agrees in 94.6% / 89.0% / 94.8% (S. aureus / E. coli / K. pneumoniae) vs 57.2% / 53.4% / 57.6% under a shuffled null; P(R later | R earlier) = 0.89 / 0.87 / 0.90 vs prevalence 0.20 / 0.20 / 0.12. Strong evidence that most cross-year bases are the same patient (or strain). Because bases live in a bounded range (1-37,325), a minority of chance collisions cannot be ruled out; grouping them only costs a little randomness.
- New splits (spectra / patients / resistant): S. aureus holdout_train 3011 / 1355 / 572, temporal_train 2275 / 1107 / 475, holdout_test 779 / 338, temporal_test 1204 / 586; E. coli 3941 / 1836 / 860, 3366 / 1585 / 742, 1020 / 459, 1386 / 710; K. pneumoniae 2320 / 1058 / 365, 1929 / 916 / 297, 540 / 265, 775 / 407. CV validation folds: 602-603 / 786-791 / 463-465 spectra, prevalence within +-0.002 across folds.
- Versus the old splits, temporal_train lost 311 / 209 / 156 spectra (S. aureus / E. coli / K. pneumoniae): patients who come back in 2018 are now dropped from training.
- sha256 of metadata.json: S. aureus `d85746ccff1a766635041c4842265e19f37c8431493c3688f517c12c4cf92cf4`, E. coli `47ca4452ff59c049ff701a76b0fc37fa05c04db27681db58da08705b84a07a6f`, K. pneumoniae `5f1d8a9e6423335df6b72da22f9788e348e4860d3d04d90aed4c254e22d22dbd`.
- After regeneration `tests/test_splits_real.py::test_zero_patient_base_overlap` passes for the three pairs (was xfail).
**Problems / open questions:**
- `patient_base` falls back to the raw string when there is no number, so all `nan_{year}_{species}` rows of a species-year would become one big group. No effect on the three pairs (0 such rows) but it matters for any new pair or multi-task (M7): those rows should be dropped or treated as one group per spectrum.
- Every result in Sessions 7-10 (and anything in `results/`) used the old splits; M2/M3/M4-dev must be rerun before comparing.
- `stratified_group_holdout` assigns a group by `round(mean label)`; a group with exactly 50% R rounds to S (banker's rounding). Minor, pre-existing.
**Files, branches and PRs touched:**
- `main` (merges of PRs #1-#7). Branch `fix/regenerate-splits-patient-base`: `data/splits/*/` (45 files), `data/README.md`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- Rerun the development chain on the new splits (at the time with `scripts/run_dev_chain.ps1`, since removed; the individual commands are in `docs/REPRODUCE.md`): baseline_tuned, m3_tuned, m4_temporal_dev, trust, adaptation (temporal), interpret_run.

---

### 2026-12-07 · Alfredo · Session 18 · Milestone(s): M4 (adaptation fix)
**Session goal:** Fix the crash of `amr_maldi.adaptation --mode temporal` seen in the dev chain (Session 17, branch `exp/dev-runs-2026-12-06`) and rerun that step.
**What was done:**
- Diagnosis: the chain failed at S. aureus -> 2017 / `mlp`, strategy `target_only`, size 10 with `ValueError: The test_size = 1 should be greater or equal to the number of classes = 2`. `configs/m4_adaptation.yaml` sets `mlp: {early_stopping: true}`; sklearn then holds out ceil(0.1 * n) = 1 sample with a stratified split, which is impossible with 10 labelled spectra.
- New `adaptation.fit_params`: for the MLP only, turns `early_stopping` off for a single fit when that stratified validation split cannot be drawn (fewer validation or training samples than classes, or a class with fewer than 2 samples). Every other parameter and every other model is unchanged; the config is not edited. Each fit where it happens prints a line to the log.
- Tests: `test_fit_params_turns_off_mlp_early_stopping_only_when_split_impossible` and the regression `test_mlp_target_only_with_ten_labelled_spectra_does_not_crash` (fails with the old code with the same error). Full suite: 231 passed.
**Decisions (and why):**
- Turn early stopping off only where it cannot run, instead of skipping the MLP at small sizes: keeps the MLP curve complete and comparable with the other models, and changes nothing where the original setting works (in practice only `target_only` at size 10 is affected; `pooled` always includes the source set).
**Results / numbers (with config and seed):**
- Rerun of `python -m amr_maldi.adaptation --config configs/m4_adaptation.yaml --mode temporal` (seed 42, development only: train 2015-2016, adapt/evaluate on 2017) launched on this branch; its summary is committed on `exp/dev-runs-2026-12-06`.
**Problems / open questions:**
- At size 10 the MLP `target_only` point is fitted without early stopping (max_iter 200), so it is not strictly the same procedure as at larger sizes; flag it on the plot.
- Fixed hyper-parameters in `m4_adaptation.yaml` are still placeholders (TODO team).
**Files, branches and PRs touched:**
- Branch `fix/adaptation-mlp-small-n` (from `fix/regenerate-splits-patient-base`): `src/amr_maldi/adaptation.py`, `tests/test_m4_adaptation.py`, `docs/BITACORA.md`, `docs/MILESTONES.md`.
**Concrete next step:**
- Review the adaptation curves on `exp/dev-runs-2026-12-06`; replace the placeholder hyper-parameters; open PRs for Javier's stacked branches and this fix.

---

### 2026-12-07 · Alfredo · Session 19 · Milestone(s): M4-M6 (team decisions before the final evaluation)
**Session goal:** Record the decisions Alfredo communicated on 2026-12-07 (stated as agreed with Javier) before integrating the development code and before the final evaluation.
**What was done:**
- Decisions recorded below. They are part of the pre-registration of the final evaluation; the frozen commit and configs are added in a later entry, before launching it.
**Decisions (and why):**
- **Integration as one PR:** Alfredo asked for `feat/m6-interpretability` + `fix/regenerate-splits-patient-base` + `fix/adaptation-mlp-small-n` in a single PR to `main`, instead of a dedicated PR for the `splits.py` change (the change and the split regeneration were already reviewed in Sessions 11 and 16).
- **Final evaluation:** one single run with `--confirm-final-evaluation` on 2018 and on B, C and D, only after the temporal-shortcut check (Session 20 or later) does not invalidate M4.
- **Abstention (M5):** the threshold is chosen with the full CV on development data, and the real error obtained is reported even if it misses the target.
- **S. aureus at site D:** use cefoxitin as a proxy for oxacillin and explain it; if there are not enough data, mark the cell as "not available".
- **INTRINSIC_RESISTANCE:** review it against EUCAST for the three pairs, complete and document it.
- **Hyper-parameters for fixed-parameter runs:** temporal ones only from fits on 2015-2016 or `temporal_train`; hospital and M6 ones from the CV on `holdout_train`. Rule: the configuration with the best mean inner AUPRC.
- **Not changed, documented as limitations:** `patient_base` turns `nan_{year}_{species}` patient numbers into one group per species-year (0 such rows in the three pairs); `stratified_group_holdout` assigns a group with exactly 50% resistant spectra to S (rounding).
**Results / numbers (with config and seed):**
- None (decisions only).
**Problems / open questions:**
- The review flagged that `adaptation --mode hospital` and `interpret_run --site-shortcut` read the frozen external test sets outside `scripts/final_evaluation.py` (both gated). Whether they are part of the final run is not yet an explicit team decision; until it is, they are not run.
**Files, branches and PRs touched:**
- `docs/BITACORA.md` on `fix/adaptation-mlp-small-n`.
**Concrete next step:**
- Merge the integration PR; run `scripts/weis_comparison.py`; split the adaptation configs and fix the hyper-parameters.

---

### 2026-12-07 · Alfredo · Session 20 · Milestone(s): M2 (Weis comparison), M4/M6 (fixed hyper-parameters per pair)
**Session goal:** Run the Weis 2022 comparison; split the temporal and hospital adaptation configs and fix the hyper-parameters of the fixed-parameter runs with the rule of Session 19.
**What was done:**
- `python scripts/weis_comparison.py --summary results/baseline_tuned/cv_summary.csv results/m3_tuned/cv_summary.csv --out results/weis_comparison` (tables on branch `exp/dev-results-integration`).
- New `amr_maldi.fixed_params`: per-pair selection from tuning results (`select_from_cv`, `select_from_temporal`), config `models` entries with `by_pair`, `resolve_models`. `adaptation` and `interpret_run` now resolve their fixed parameters per pair; in M6 the explained LightGBM uses the `lightgbm` entry of `models` unless `importance.lightgbm` is given.
- `configs/m4_adaptation.yaml` split into `configs/m4_adaptation_temporal.yaml` (`mode: temporal`) and `configs/m4_adaptation_hospital.yaml` (`mode: hospital`); `adaptation.check_mode` refuses a config run in the other mode.
- New `scripts/select_fixed_params.py` writes the `models` block of a config (provenance comment included). Commands used:
  - temporal: `--temporal results/m4_temporal_dev/temporal_dev.csv --tuning-config configs/m4_temporal_dev.yaml --config configs/m4_adaptation_temporal.yaml`
  - hospital and M6: `--cv results/baseline_tuned/cv_per_fold.csv results/m3_tuned/cv_per_fold.csv --tuning-config configs/baseline_tuned.yaml configs/m3_tuned.yaml --config configs/m4_adaptation_hospital.yaml configs/m6_interpret.yaml`
- Adaptation metrics now carry an `early_stopping_off` column (review note, Session 18). `check_mode` is also called inside `run_temporal_adaptation` / `run_hospital_adaptation`, not only from the CLI.
- Tests: `tests/test_fixed_params.py` (5), 2 new in `test_m4_adaptation.py`, 1 new in `test_m6_interpret.py`. Full suite: 239 passed.
**Decisions (and why):**
- "Best mean inner AUPRC" cannot be computed from the saved CV results: each outer fold sampled its own 8 candidates (seed + fold), so every configuration has a single inner score. Implemented rule: per pair and model, the outer-fold winner with the highest inner AUPRC. Re-scoring every winner on every inner split would cost about as much as the original tuning; not done. Needs team sign-off (deviation from the wording of Session 19). Review note: M6 shift-robustness is scored on the same holdout_train CV folds that chose these parameters (development data, mild optimism).
- Temporal parameters come only from the m4_temporal_dev tuning on the 2015-2016 pool (one tuning per pair and model, so no choice is needed). `holdout_train` contains 607-1105 spectra from 2018 per pair, all of which are in `temporal_test`, so its CV must not choose parameters for anything evaluated on 2018.
- The L1 logistic regression of M6 (`importance.lr_l1_C: 0.05`) is an explanation model, not a tuned one; left as is.
**Results / numbers (with config and seed):**
- Weis 2022 comparison (CV on holdout_train, ours vs reported): AUROC higher by +0.07 to +0.13 for every model except K. pneumoniae MLP (+0.01); AUPRC higher by +0.18 to +0.45 (e.g. E. coli LightGBM 0.753 vs 0.30, S. aureus LightGBM 0.796 vs 0.49). Not explained yet. Candidate causes: different year range or preprocessing, the reference numbers themselves (the config has a TODO to double-check them against the published Fig. 2), or a residual shortcut (spectra predict the year with AUROC 0.94-0.98 and prevalence falls by year; checked in the next session). Must be resolved before the poster.
**Problems / open questions:**
- Reference values in `configs/weis2022_reference.yaml` still need checking against the published article.
**Files, branches and PRs touched:**
- Branch `feat/fixed-params-per-pair`: `src/amr_maldi/fixed_params.py`, `src/amr_maldi/adaptation.py`, `src/amr_maldi/interpret_run.py`, `scripts/select_fixed_params.py`, `scripts/smoke_synthetic.py`, `configs/m4_adaptation_{temporal,hospital}.yaml`, `configs/m6_interpret.yaml`, tests, docs.
**Concrete next step:**
- Rerun `adaptation --mode temporal` and `interpret_run` with the fixed parameters; temporal-shortcut check.

---

### 2026-12-07 · Alfredo · Session 21 · Milestone(s): M1/M4 (preparation of the final evaluation)
**Session goal:** Apply the Session 19 decisions on expected resistance and on the S. aureus proxy at DRIAMS-D before the final evaluation.
**What was done:**
- `INTRINSIC_RESISTANCE` reviewed against the EUCAST Expected Resistant Phenotypes v1.2 PDF (13 January 2023; text extracted from the official file): Enterobacterales header (benzylpenicillin, glycopeptides, lipoglycopeptides, fusidic acid, macrolides with exceptions, lincosamides, streptogramins, rifampicin, oxazolidinones), rule 1.7 K. pneumoniae complex (ampicillin/amoxicillin, ticarcillin), no E. coli row, Gram-positive header (aztreonam, temocillin, polymyxin B/colistin, nalidixic acid) and rule 4.5 S. aureus (ceftazidime). Added the missing entries with every DRIAMS column variant; azithromycin left out (EUCAST footnote); daptomycin kept for Enterobacterales (not in EUCAST, no Gram-negative activity). Test `test_intrinsic_list_follows_eucast_v1_2_for_the_three_species`.
- Cefoxitin proxy for S. aureus / oxacillin at DRIAMS-D (`external.PROXY_LABELS`: `Cefoxitin_screen`, then `Cefoxitin`; `final_eval.attach_labels` uses it; external results get a `label_source` column). Sufficiency rule committed before running the generator (commit a7cd40a): at least 30 resistant and 30 susceptible proxy-labelled spectra, otherwise "not available". This was not a blind pre-registration: an earlier entry already noted that D reports no oxacillin/cefoxitin for S. aureus. `python scripts/generate_external_splits.py --add-proxy` only touches cells recorded as not available.
**Decisions (and why):**
- Proxy order: the cefoxitin screen first, because EUCAST uses cefoxitin as the surrogate to detect methicillin (oxacillin) resistance in S. aureus.
**Results / numbers (with config and seed):**
- DRIAMS-D 2018 has 2,174 S. aureus rows and **none** has a value in `Cefoxitin_screen`, `Cefoxitin` or `Oxacillin` (checked the distinct values only). The S. aureus / D cell stays **not available**; `external/metadata.json` records the reason. No external test CSV changed.
- None of the three pairs is affected by the expected-resistance list, so the frozen splits do not change.
**Problems / open questions:**
- None.
**Files, branches and PRs touched:**
- Branch `feat/final-eval-prep`: `src/amr_maldi/labels.py`, `src/amr_maldi/external.py`, `src/amr_maldi/final_eval.py`, `scripts/generate_external_splits.py`, tests, `data/splits/Staphylococcus_aureus_Oxacillin/external/metadata.json`, docs.
**Concrete next step:**
- Temporal-shortcut check; then freeze the commit and configs and run the final evaluation.

---

### 2026-12-07 · Alfredo · Session 22 · Milestone(s): M4/M6 (temporal-shortcut check), M5 (thresholds for the final run)
**Session goal:** Check whether the year signal in the spectra invalidates M4 (stop condition before the final evaluation), and fix the abstention thresholds for the final run with the Session 19 rule.
**What was done:**
- New `amr_maldi.shortcut_check` + `scripts/temporal_shortcut_check.py` (saved development predictions only): pooled vs within-year AUROC, AUROC of a year-only score (out-of-fold year prevalence), and in-time vs out-of-time AUPRC with the in-time set subsampled to the out-of-time prevalence. Outputs `results/temporal_shortcut/cv_within_year.csv`, `temporal_prevalence_matched.csv`.
- New `selective.thresholds_from_predictions` / `apply_thresholds`, `scripts/abstention_thresholds.py` and `scripts/final_evaluation.py --abstention-thresholds`: thresholds are fitted on the full development predictions (raw probabilities) and applied unchanged to the final predictions. External sites: thresholds from the holdout_train CV predictions; temporal 2018: from the m4_temporal_dev predictions (2015-2017 only; the script refuses 2018 rows). Written to `results/m5_trust/final_thresholds_{external,temporal}.csv` **before** the final evaluation.
- Tests: `tests/test_shortcut_check.py` (4), 1 new in `tests/test_m5_trust.py`. Full suite: 247 passed.
**Decisions (and why):**
- The shortcut does **not** invalidate M4, so the final evaluation goes ahead (stop condition of Alfredo's plan not met).
- Final abstention uses raw probabilities (no recalibrator is carried into the final run).
- Review: thresholds files carry a `mode` column and `final_evaluation.py` refuses a file fitted for the other mode before touching test data (an external file used for the 2018 final would leak 2018 DRIAMS-A labels); `apply_thresholds` raises if a (pair, model) has no thresholds; the "no 2018" guard is a tested library function (`selective.check_no_year`).
- Temporal thresholds pool the in-time CV predictions (2015-2016, ~2.3k rows) and the out-of-time 2017 predictions (~17.5k rows) of models trained on 2015-2016; neither is the final model trained on 2015-2017. Defensible (development data only) but stated as a limitation.
- The shortcut check runs from CLI arguments with seed 42 (subsampling seed of the matched AUPRC; its std reflects subsampling only, 200 repetitions), not from a YAML.
**Results / numbers (with config and seed):**
- CV on holdout_train (OOF predictions pooled over folds, 5 models x 3 pairs): pooled AUROC minus within-year AUROC = 0.000 to 0.014; a score that only knows the year reaches AUROC 0.48 (E. coli), 0.52 (K. pneumoniae), 0.55 (S. aureus). The year signal (M6: year predictable with AUROC 0.94-0.98) is not what the resistance models exploit. This also means the gap with Weis 2022 (Session 20) is not explained by a year shortcut.
- Temporal dev (train 2015-2016, in-time CV vs out-of-time 2017): prevalence falls from 0.23 / 0.21 / 0.17 to 0.18 / 0.20 / 0.15 (S. aureus / E. coli / K. pneumoniae). Matching prevalence shrinks the AUPRC drops by 0.01-0.05: after matching, E. coli shows no drop for LR/LightGBM/CNN (-0.03 to -0.01) and 0.04-0.07 for GP/MLP; S. aureus 0.01-0.09; K. pneumoniae from -0.09 (MLP) to +0.12 (GP). M4 should report AUROC (prevalence-free) and prevalence-matched AUPRC next to the raw values.
- Thresholds with no feasible call on development data (`t_lo=-inf`, `t_hi=inf`, coverage 0): 1 of 45 external rows and 7 of 45 temporal rows; the final report must say so.
- Final thresholds, in-sample development coverage (mean over pairs/models): policy 2%/10%: 0.10 external, 0.06 temporal; 5%/10%: 0.26 / 0.23; 10%/20%: 0.87 / 0.76.
**Problems / open questions:**
- None blocking.
**Files, branches and PRs touched:**
- Branch `feat/pre-final-checks`: `src/amr_maldi/shortcut_check.py`, `src/amr_maldi/selective.py`, `scripts/temporal_shortcut_check.py`, `scripts/abstention_thresholds.py`, `scripts/final_evaluation.py`, tests, result tables, docs.
**Concrete next step:**
- Integrate the development results; pre-register and run the final evaluation once.

---

### 2026-12-07 · Alfredo · Session 23 · Milestone(s): M2 (why we are above Weis 2022), pre-final hold
**Session goal:** Javier asked to explain the gap with Weis 2022 (Session 20) before the final evaluation: verify the reference numbers, look for leakage, conclude. If leakage: no final run. If only a reference/scheme difference: document and wait for the go-ahead.
**What was done:**
- Reference check. The published Nature Medicine article (doi:10.1038/s41591-021-01619-9) could not be read: nature.com redirects to a login; Europe PMC lists it as not open access and not in PMC; the bioRxiv preprint refuses automated fetches (HTTP 403). The authors' code repository README (github.com/BorgwardtLab/maldi_amr, "work in progress") has a results table for E. coli with ceftriaxone: LightGBM AUROC 0.896 +- 0.014 / AUPRC 0.794 +- 0.021, LR 0.874 +- 0.013 / 0.744 +- 0.022, without stating years, split or repetitions. These are close to ours (LightGBM 0.869 / 0.753, LR 0.818 / 0.649) and far from the values in `configs/weis2022_reference.yaml` (LightGBM 0.74 / 0.30, LR 0.70 / 0.24), which were taken from the preprint and are still marked TODO "double-check against the published Fig. 2".
- Leakage audit, `python scripts/leakage_audit.py` (holdout_train CV folds, development data only):
  - Every fold: no shared patient group, no shared spectrum code, no exact duplicate spectrum between training and validation (0 duplicate vectors in the whole holdout_train of each pair).
  - Nearest-neighbour cosine similarity of each validation spectrum to the training spectra: median 0.945 in every pair and fold, 99th percentile 0.976-0.982; no validation spectrum reaches 0.999 and at most 0.2% reach 0.99. For reference, two spectra of the same patient have median cosine 0.77-0.85 (90th percentile 0.95), and random pairs of different patients reach 0.95 at the 99.9th percentile: the nearest neighbours are what one expects from ~2,400 unrelated spectra, not replicates of the same isolate.
  - 1-NN label agreement 0.80-0.84 / 0.75-0.77 / 0.79-0.83 (S. aureus / E. coli / K. pneumoniae) vs majority rate 0.81 / 0.78 / 0.84: a nearest-neighbour "memory" predicts no better than the majority class, so there is no sign of near-duplicate memorisation.
  - Inputs: the models only see the 6000 binned intensities read from `binned_6000/{year}/{code}.txt` (`data.read_binned_spectrum`); no label, year, group or code enters `X`.
- Independent evidence: in the temporal development experiment (train 2015-2016, test 2017, patients seen in later years removed from training) E. coli LightGBM still reaches AUROC 0.82 and AUPRC 0.68, and the year shortcut does not inflate CV results (Session 22).
**Decisions (and why):**
- Conclusion: **no leakage found**. The most likely explanation is the reference values or the evaluation scheme [correction, Session 28: the published abstract confirms the best-model AUROCs 0.80 / 0.74 / 0.74, so wrong reference values are unlikely for those; per-model values and AUPRCs remain unverified, and the explanation stays provisional] (the reference numbers could not be checked against the published article; the authors' own repository reports E. coli/ceftriaxone values similar to ours). This cannot be confirmed without the published Fig. 2 and Methods.
- As agreed with Javier, the final evaluation is **on hold** until Alfredo/Javier give the go-ahead.
- Recorded (Javier and Alfredo, 2026-12-07): the fixed-parameter selection rule "outer-fold winner with the highest inner AUPRC" is accepted as a documented **deviation** from "best mean inner AUPRC" (Session 20). `adaptation --mode hospital` and `interpret_run --site-shortcut` are authorised, but only inside the single final evaluation and after the pre-registration.
**Results / numbers (with config and seed):**
- See above (audit seed 0 for the random different-patient pairs).
**Problems / open questions:**
- Someone with journal access must read the published Fig. 2 / Extended Data and Methods (years, split, repetitions, AUPRC positive class) and correct `configs/weis2022_reference.yaml`.
**Files, branches and PRs touched:**
- Branch `exp/dev-results-integration`: `scripts/leakage_audit.py` (output in `results/leakage_audit/leakage_audit.txt`), `docs/BITACORA.md`, `docs/MILESTONES.md`, and the integrated development results from `exp/dev-runs-2026-12-06`: `results/{baseline_tuned,m3_tuned,m4_temporal_dev,m5_trust,weis_comparison}/`, `logs/dev_chain_2026-12-06_1804/` (its `05_m4_adaptation.log` is the provisional run that crashed with the MLP early-stopping error fixed in Session 18; those results are not integrated) and `scripts/run_dev_chain.ps1` (later removed; its commands are listed in `docs/REPRODUCE.md`).
**Concrete next step:**
- Wait for the go-ahead; then pre-registration and the single final evaluation.
- **Update, 2026-12-07 (same day, after this entry was shown to him):** Alfredo gave the go-ahead ("if everything is fine, continue with the final evaluation and finish the whole work"; translated from Spanish). No test data has been read yet; the final evaluation is pre-registered in the next entry before it is launched.

---

### 2026-12-07 · Alfredo · Session 24 · Milestone(s): M4/M5/M6 — PRE-REGISTRATION of the final evaluation
**Session goal:** Freeze code, configs and decisions before the single final evaluation (go-ahead recorded at the end of Session 23).
**What was done (frozen before any test label is read):**
- **Code:** `main` at the merge commit of this pre-registration PR. `src/` and `configs/` are identical to `e62bbdd` (and to `0206103`; this PR only adds docs). The exact merge SHA is written in the final-results entry, and every run records its git commit in its `*_run_info.json`.
- **Frozen inputs (git blob ids, unchanged since `0206103`):** `configs/m4_final.yaml` b9477fad1fa7877132542eafa997adddc035020a; `configs/m4_adaptation_hospital.yaml` 1503e294f0d606dcc36a8c45e64022d5a0c76041; `configs/m6_interpret.yaml` b7f0a8c192b2eb3caacff73b9d101883b6a1ff1a; `results/m5_trust/final_thresholds_temporal.csv` ea56640e975c8a9f4ea40a3d69cd6fbf1e09ee3b; `results/m5_trust/final_thresholds_external.csv` d1b38d1f7d1183ab6f5247fdc3e32c5412da86d8. These blob ids are checked again in the detached run worktree before launching. Frozen splits: `data/splits/*` as committed in Session 16 (SHA-256 in each `metadata.json`) and `external/` (Sessions 7 and 21).
- **Runs, each executed once, in this order** (seed 42, `MLSALUD_DATA_DIR=D:\DRIAMS`, `OMP_NUM_THREADS=1`), from a detached worktree at the frozen commit, logs in `logs/final_eval_2026-12-07/`:
  1. `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode temporal --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_temporal.csv` (tune + fit on `temporal_train` 2015-2017, score `temporal_test` 2018) -> `results/m4_final/final_temporal.csv`, `final_temporal_abstention.csv`, `final_temporal_run_info.json` (+ `final_temporal_predictions.csv`, not committed).
  2. `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode external --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_external.csv` (tune + fit on DRIAMS-A `holdout_train`, score B, C, D) -> `results/m4_final/final_external.csv`, `final_external_abstention.csv`, `final_external_run_info.json` (+ predictions, not committed).
  3. `python -m amr_maldi.adaptation --config configs/m4_adaptation_hospital.yaml --mode hospital --confirm-final-evaluation` -> `results/m4_adaptation_hospital/adaptation_summary.csv`, `adaptation_metrics.csv`, `run_info.json` (+ predictions and figures, not committed).
  4. `python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml --site-shortcut --confirm-final-evaluation` -> `results/m6_interpret/site_shortcut.csv`.
- **What is reported (all models, all cells; no model or threshold is chosen on test results):** AUROC, AUPRC, sensitivity at 90% specificity, ECE and Brier with 95% bootstrap intervals (1000 resamples, 2.5/97.5 percentiles): patient-level for 2018, spectrum-level for B/C/D (no patient id; may underestimate variance). Low-power cells (S. aureus@B, K. pneumoniae@B: < 30 resistant) are reported as low power, not as evidence of (non-)transfer. S. aureus@D is not available (Session 21). Because AUPRC depends on prevalence (Session 22), the development-vs-final comparison is reported with AUROC, raw AUPRC and the development AUPRC after subsampling the development predictions to the final set's prevalence (`shortcut_check.prevalence_matched_auprc`, 200 repetitions, seed 42). Development predictions used: holdout_train CV out-of-fold predictions for B/C/D, and the 2017 out-of-time predictions of the 2015-2016 models for 2018; computed after the runs from saved predictions (one-off analysis, code recorded in the final-results entry). Abstention: coverage, false-susceptible and false-resistant rates at the frozen thresholds (raw probabilities), stating the rows with no feasible thresholds (7/45 temporal, 1/45 external) and the error actually obtained even when it misses the target (Session 19). Hospital adaptation: AUROC/AUPRC vs number of labelled site spectra per strategy (mean +- std over 5 repeats). Site shortcut: AUROC of A-vs-site classifiers from the spectrum alone.
- **Comparisons stated in advance:** development (CV on holdout_train; 2017 temporal dev) vs final per pair and model; 2018 vs B/C/D; whether `pooled` adaptation recovers performance at the external sites. Development numbers are not revised after seeing the test results.
**Decisions (and why):**
- All decisions of Sessions 19-23 apply (hyper-parameter rule as an accepted, documented deviation; hospital adaptation and site shortcut only inside this single final evaluation).
- If a run crashes, only the crashed part is fixed and rerun, and the logbook says so; nothing is rerun after looking at metrics.
**Results / numbers (with config and seed):**
- None yet (pre-registration).
**Problems / open questions:**
- Weis 2022 reference values unverified (Session 23).
**Files, branches and PRs touched:**
- `docs/BITACORA.md`, `docs/MILESTONES.md` on `docs/preregistration-final-v2` (supersedes the closed PR #12, which preceded the integration of Session 23).
**Concrete next step:**
- Merge this entry, verify the blob ids in the run worktree, then launch the four runs once.

### 2026-12-08 · Alfredo · Session 25 · Milestone(s): M4/M5/M6/M8 — FINAL EVALUATION results (run once, as pre-registered)
**Session goal:** Run the single pre-registered final evaluation (Session 24), integrate the development rerun with fixed per-pair parameters, and close the project's experimental part.
**What was done:**
- **Development rerun (no test data)** with the fixed per-pair parameters (Session 20), from a detached worktree at `8241674`: temporal adaptation (`configs/m4_adaptation_temporal.yaml`, 1 h 39 min) and M6 (`configs/m6_interpret.yaml`, 1 h 32 min), both exit 0. Logs: `logs/dev_rerun_2026-12-07/`. Results: `results/m4_adaptation_temporal/`, `results/m6_interpret/` (aggregates; `importance.csv`, figures and predictions not committed).
- **Final evaluation, executed once** from a detached worktree at the pre-registration merge commit `e8cc52bfb19963109ce8e4589f916fe7a66da46b` (`final_temporal_run_info.json`, `final_external_run_info.json` and `m4_adaptation_hospital/run_info.json` record it; the site-shortcut run writes no run_info, its provenance is `logs/final_eval_2026-12-07/00_chain.log` and `04_site_shortcut.log`, while `results/m6_interpret/run_info.json` belongs to the development rerun at `8241674`), scheduled task, logs in `logs/final_eval_2026-12-07/`, in the pre-registered order, all exit 0: (1) 2018 temporal test, 2026-12-07 18:55-20:00; (2) external B/C/D, 20:00-21:19; (3) hospital adaptation, 21:19-13:12 next day (15 h 53 min); (4) site shortcut, 13:12-13:26. No run crashed, nothing was rerun, no configuration was changed.
- **Pre-registered dev-vs-final comparison** at matched prevalence, computed afterwards from saved predictions: `scripts/prevalence_matched_final.py` (new function `shortcut_check.dev_vs_final_table`, tested; 200 repetitions, seed 42) -> `results/m4_final/prevalence_matched.csv`.
- `docs/REPRODUCE.md`: every table -> config -> command, including the final runs.
**Decisions (and why):**
- All decisions of Sessions 19-24 applied unchanged. Results are reported for every model and cell; no model, threshold or configuration was chosen after seeing test results. Development numbers are not revised.
**Results / numbers (seed 42; 95% bootstrap CIs in the CSVs; ranges over LR, LightGBM, MLP, PIKE-GP unless stated):**
- **2018 temporal test** (train 2015-2017, `results/m4_final/final_temporal.csv`): AUROC S. aureus-oxacillin 0.81-0.87 (best PIKE-GP 0.865 [0.814, 0.910]), E. coli-ceftriaxone 0.83-0.86, K. pneumoniae-ceftriaxone 0.74-0.79; AUPRC 0.60-0.70, 0.65-0.73, 0.46-0.61; ECE 0.03-0.11. Performance is largely kept in time: for E. coli and K. pneumoniae the final AUROC is at or above the 2017 out-of-time development values (0.75-0.82, 0.68-0.76); for S. aureus it is slightly lower for every model (e.g. LR 0.816 vs 0.868, PIKE-GP 0.865 vs 0.878; development 0.83-0.88), and the AUPRC is above the development AUPRC matched to the 2018 prevalence for E. coli and K. pneumoniae; for S. aureus it is 0.02-0.08 below it for LR, LightGBM and PIKE-GP (MLP above). (The final models use one more training year than the 2015-2016 development models.)
- **External sites B/C/D** (train DRIAMS-A holdout_train, `final_external.csv`): clear loss of transfer. E. coli: AUROC B 0.75-0.83, C 0.61-0.64, D 0.74-0.78 (CV 0.80-0.86). S. aureus: B 0.71-0.82 (low power, 21 R), C 0.62-0.64 (CV 0.84-0.90). K. pneumoniae: B 0.34-0.53 (low power, 18 R), C 0.51-0.60, D 0.58-0.65 (CV 0.74-0.80): no useful transfer. The AUPRC loss remains after matching the development prevalence (e.g. S. aureus@C matched dev 0.49-0.63 vs 0.10-0.13; K. pneumoniae@D 0.26-0.48 vs 0.09-0.24), so it is not only lower prevalence. Calibration degrades at the external sites (ECE up to 0.52 for PIKE-GP at S. aureus@B). S. aureus@D: not available (Session 21).
- **1D-CNN** is the weakest method in 2018 (AUROC 0.59-0.73) and at the E. coli and S. aureus external sites (0.53-0.66), as in development; at the K. pneumoniae sites, where every method is near chance, it is not (B 0.60, the highest; C 0.52; D 0.61).
- **Abstention at the frozen thresholds** (`final_*_abstention.csv`): coverage is very low at the strict targets (median 4-16% of spectra receive a call at 2%/5% false-susceptible) and high at the loose one (median 88-93% at 10%/20%). Among rows that make calls, the false-susceptible target is met in 15/34 rows in 2018 and 41/74 at the external sites; the false-resistant target in 11/18 rows in 2018 and 3/95 at the external sites. Rows with no feasible thresholds (as pre-registered): 7/45 in 2018 and 3/120 external (1/45 per site); a further 3 (2018) and 12 (external) rows have feasible thresholds but no spectrum receives a call (zero coverage 10/45 and 15/120). The error targets hold in time only partly and fail at the external sites (false-resistant above all); as in development (Session 22), abstention is not safe to deploy across sites without local recalibration.
- **Hospital adaptation** (`results/m4_adaptation_hospital/`, mean over the 5 models, AUROC; 0 labelled = `source_only`): `pooled` with up to 200 labelled site spectra [corrected in Session 28: the nominal size 200 is capped at each site's adaptation pool, about half of its spectra: ~106 E. coli@B, ~76 K. pneumoniae@B, ~172 S. aureus@B, ~184 K. pneumoniae@C; the other cells reach 200] recovers part of the loss where the source model transfers poorly: E. coli@C 0.62 -> 0.71, K. pneumoniae@C 0.50 -> 0.71, K. pneumoniae@B 0.42 -> 0.57, S. aureus@C 0.60 -> 0.68, E. coli@B 0.73 -> 0.81, S. aureus@B 0.72 -> 0.77; little or no gain at D (E. coli@D 0.73 -> 0.72, K. pneumoniae@D 0.62 -> 0.64). `pooled` beats `target_only` in every cell except K. pneumoniae@B (10 and 25 labelled) and K. pneumoniae@C (10), where `target_only` is slightly higher; `align_means` does not change ranking; `recalibrate` changes AUROC only by flipping or keeping the sign of the score, which helps where the source model is below chance (K. pneumoniae@B 0.42 -> 0.59) and can hurt with 10 spectra (E. coli@D 0.62).
- **Site shortcut** (`results/m6_interpret/site_shortcut.csv`): the spectrum alone identifies the hospital (A vs B/C/D) with AUROC 0.995-1.000 for every pair and probe. Spectra carry a strong site signature, consistent with the loss of transfer.
- **M6 (development, fixed parameters):** permuted-label sanity check passed (val AUROC 0.78-0.89 real vs 0.48-0.53 permuted, per-species means; top-k overlap real vs permuted 0.02-0.08). Fold-to-fold top-k overlap: LightGBM-SHAP 0.57-0.82, L1-LR 0.47-0.65; LR vs LightGBM agreement 0.38-0.48. m/z 2415 in MRSA: weak univariate signal (AUROC 0.53), ranked 63-398 of 6000 bins (better than under permuted labels, 517-2935): weak support, not a strong marker on binned 3 Da data. Mass shifts: a 1-bin (3 Da) shift lowers the mean AUROC by about 0.02-0.04 (per model 0.01-0.07) and 3 bins by 0.12-0.19; explanations change strongly with 1 bin (cosine 0.15-0.36 aligned). Year predictable from the spectrum (AUROC 0.94-0.98; does not inflate M4, Session 22).
- **Temporal adaptation (development, fixed parameters):** `results/m4_adaptation_temporal/adaptation_summary.csv` (2015-2016 -> 2017).
**Problems / open questions:**
- MLP `target_only`/`pooled` fits with 10 labelled spectra run without early stopping (no stratified validation possible) and raise sklearn ConvergenceWarning (200 iterations); kept as configured (pre-registered), noted as a limitation of the 10-spectrum cells.
- B/C/D have no patient id: spectrum-level bootstrap may underestimate the variance. Low power: S. aureus@B, K. pneumoniae@B.
- Weis 2022 reference values from the preprint remain unverified against the published article (Session 23); the authors' repository values agree with ours.
- Limitations recorded (Session 19): `patient_base` maps `nan` patient numbers to one group per species-year; 50% rounding in the split sizes.
- Hyper-parameter rule (outer-fold winner with the highest inner AUPRC) is an accepted deviation (Session 23).
- **Per-spectrum final predictions deleted (2026-12-08, after merge of PR #15):** `final_temporal_predictions.csv`, `final_external_predictions.csv` and the hospital-adaptation predictions lived only in the run worktree `C:\dev\MLSalud_final`, which was removed with `git worktree remove --force` during cleanup without copying them first (our mistake). The committed aggregates, including `prevalence_matched.csv`, were computed before the deletion and are unaffected, but any new analysis of the final predictions (and recomputing `prevalence_matched.csv`) would need the final evaluation to be rerun, which is not allowed. Development predictions (`results/*/cv_predictions.csv`, `temporal_dev_predictions.csv`) are still on Alfredo's machine.
**Files, branches and PRs touched:**
- `results/m4_final/`, `results/m4_adaptation_hospital/`, `results/m4_adaptation_temporal/`, `results/m6_interpret/`, `logs/dev_rerun_2026-12-07/`, `logs/final_eval_2026-12-07/`, `scripts/prevalence_matched_final.py`, `src/amr_maldi/shortcut_check.py`, `tests/test_shortcut_check.py`, `docs/REPRODUCE.md`, `docs/MILESTONES.md`, on `exp/final-results`. `results/m4_*/` is git-ignored; the aggregate CSVs were added with `git add -f` on purpose.
**Concrete next step:**
- Poster (M8) from these tables; final README; check the Weis 2022 published values when the article is accessible. No further test-set evaluation is allowed.

### 2026-12-08 · Alfredo · Session 26 · Milestone(s): M5/M8 — M5 figures committed for the poster
**Session goal:** Make the calibration figures available to the whole team for the poster.
**What was done:**
- Committed the 24 figures in `results/m5_trust/figures/` (reliability diagrams and risk-coverage curves; per pair: CV baselines, CV M3, temporal development in-time and out-of-time). They were produced by the M5 run of the development chain (`logs/dev_chain_2026-12-06_1804/00_chain.log`, 2026-12-06 23:54, commit `2271f5c`), the same run as the committed `results/m5_trust/*.csv`. Development data only (no test sets). Each file < 300 KB.
- `docs/REPRODUCE.md`: figures note updated.
**Decisions (and why):**
- Exception to "figures are not committed", requested by Alfredo so both teammates can work on the poster from the repository.
**Results / numbers (with config and seed):**
- None new (`configs/m5_trust.yaml`, seed 42).
**Problems / open questions:**
- Figures of temporal adaptation and M6 (development) are not in the repo: they can be regenerated with `docs/REPRODUCE.md` (~3 h). Hospital-adaptation figures were lost with the run worktree (Session 25) and must be redrawn from `results/m4_adaptation_hospital/adaptation_summary.csv`.
**Files, branches and PRs touched:**
- `results/m5_trust/figures/`, `docs/REPRODUCE.md`, `docs/BITACORA.md` on `exp/m5-calibration-figures`.
**Concrete next step:**
- Poster (M8).
### 2026-12-08 · Alfredo · Session 27 · Milestone(s): M0/M3 — Mac migration check and PIKE-GP NaN diagnosis
**Session goal:** After moving the project from Windows to a Mac (data on `/Volumes/PortableSSD/DRIAMS`), run the session protocol and diagnose why `test_pike_gp_fits_and_separates` fails with NaN on the Mac (it passes on Windows) without changing code or tests to make it pass.
**What was done:**
- Protocol: `git pull` (up to date), `make check` on `main` (`ef4fc53`): lint green, pytest 249 passed / 1 failed (`test_pike_gp_fits_and_separates`). `amr_maldi.data.load_partition(..., "holdout_train")` loads 3011 / 3941 / 2320 spectra (S. aureus / E. coli / K. pneumoniae) and all binned spectra are read from the SSD (finite, 6000 bins). `OMP_NUM_THREADS=1` is exported for every process: three different `libomp` copies are loaded in one process (scikit-learn's, Homebrew's used by LightGBM, and torch's; `python -m threadpoolctl`), consistent with the OpenMP hang seen without it.
- The project dossier and the teammate's to-do document were not found on this Mac (`~/Documents/MLSalud_docs/` does not exist and nothing similar is in the home folder or on the SSD). The tasks of this and the following sessions follow my own notes of the team's to-do list; where they depend on the missing document, the logbook says so.
- **PIKE-GP NaN diagnosis.** Chain of events, reproduced step by step on the test's synthetic data (80 spectra, 120 bins):
  1. `GaussianProcessClassifier.predict_proba` returns NaN because the latent variance is negative (`latent_var` -41 to -22 with prior variance 100; `RuntimeWarning: invalid value encountered in sqrt` in `sklearn/gaussian_process/_gpc.py`). It is not round-off: the correct variance, computed from `B = I + W^1/2 K W^1/2` with `np.linalg.solve`, is +3.4 to +8.6, and `B` is well conditioned (eigenvalues 1 to 74).
  2. sklearn computes `v = scipy.linalg.solve(L_, W^1/2 K*)` with `L_ = scipy.linalg.cholesky(B, lower=True)`. On the Mac `L_` is not lower-triangular and `L_ @ L_.T` differs from `B` by up to 10.
  3. Isolated: `scipy.linalg.cholesky(A, lower=True)` is wrong for every SPD matrix with n >= 33 (C or Fortran order); `lower=False`, `numpy.linalg.cholesky`, `cho_factor`/`cho_solve`, `solve`, `eigh`, `svd`, `qr`, `lstsq` are correct. The lower triangle is exactly the right factor (identical to numpy's), and the raw LAPACK call `scipy.linalg.lapack.dpotrf(A, lower=1, clean=1)` is correct: the defect is that scipy's new batched Cholesky path does not clear the upper triangle.
  4. Which build: scipy **1.18.1** linked to **Accelerate** (the macOS 14+ arm64 wheel) fails; scipy 1.18.0 + Accelerate fails; scipy **1.17.1 + Accelerate passes**; scipy **1.18.1 built with OpenBLAS** (the macOS 12 arm64 wheel, installed in a scratch folder) **passes** on this same Mac. `VECLIB_MAXIMUM_THREADS=1` does not help. The full test suite passes (250/250) with either alternative, without touching code or tests.
- **Cause:** a defect of scipy 1.18.x in its Accelerate builds (lower-triangular Cholesky does not zero the upper triangle), not of PIKE-GP or of our code. The Windows environment uses the OpenBLAS build of scipy. scipy was not in the list of "identical versions" (numpy, scikit-learn, lightgbm, torch): it is the package whose build differs.
- **Impact on other models:** none found. LR (lbfgs / liblinear), LightGBM, MLP, SHAP and our code never call `scipy.linalg.cholesky` (checked with grep over `src/`, `scripts/` and the sklearn estimators used). PIKE-GP results computed on Windows are not affected. PIKE-GP must not be run on this Mac until the environment is fixed.
- **Proposed fix (this PR, separate from the experiments):** `pyproject.toml` requires `scipy<1.18` on macOS only (environment marker; Windows/Linux unchanged), plus the regression test `tests/test_linalg_backend.py`, which reproduces the defect (fails with the installed scipy 1.18.1 + Accelerate, passes with 1.17.1 or with the OpenBLAS build). After merging, Mac users run `pip install -e ".[dev]"` (installs scipy 1.17.1).
**Decisions (and why):**
- No code or existing test was changed to make the PIKE test pass (we do not edit tests to make them pass). The project `.venv` on the Mac is **left at scipy 1.18.1** for the rest of this session so that every new experiment runs in one fixed environment; none of them uses PIKE-GP. `make check` therefore stays red on this Mac with exactly this known failure (plus the new regression test) until the fix is merged and the environment reinstalled.
- macOS-only pin rather than a global one: conservative, it does not change the numerical environment of Windows/Linux runs.
**Results / numbers (with config and seed):**
- Diagnosis scripts lived in the session scratchpad (not committed); everything needed to reproduce is the new regression test.
**Problems / open questions:**
- A newer scipy release may fix the defect; then the pin can be relaxed (the regression test tells).
**Files, branches and PRs touched:**
- `pyproject.toml`, `tests/test_linalg_backend.py`, `docs/BITACORA.md`, `docs/MILESTONES.md` on `fix/scipy-cholesky-macos`.
**Concrete next step:**
- Team review of the pin; reinstall the Mac environment after merge and confirm `make check` is green there.

### 2026-12-08 · Alfredo · Session 28 · Milestone(s): M8 — Task 7, documentation corrections
**Session goal:** Task 7 of the teammate's to-do list: correct the flagged sentences in MILESTONES, BITACORA, README and data/README.
**What was done:**
- The to-do document itself was not available on this Mac (Session 27), so the flagged sentences were identified from my own notes of that list: "200 spectra" -> "up to 200", the explanation about Weis, the outdated lines in `data/README.md`, and the TODO of `configs/weis2022_reference.yaml`.
- **"200 spectra" -> "up to 200"** (MILESTONES M4, Session 25 results). Checked in the committed results why it is "up to": `adaptation.py` labels `pool[:k]`, and the adaptation pool is about half of each site's spectra, so at the nominal size 200 the number actually labelled is about 106 (E. coli@B), 76 (K. pneumoniae@B), 172 (S. aureus@B) and 184 (K. pneumoniae@C), estimated from the committed `n_eval` in `results/m4_adaptation_hospital/adaptation_metrics.csv` (no test file was read). The other four cells reach 200. Both sentences now say so.
- **Weis explanation.** PubMed (PMID 35013613, doi:10.1038/s41591-021-01619-9) has the abstract but no full text (not in PMC). The abstract's AUROCs for the best model per pair (0.80 / 0.74 / 0.74) match the reference config, so for those values a transcription error is unlikely, and the earlier sentence "most likely the reference values" was too strong. MILESTONES M2 now says the gap is **not explained yet (provisional)** and points to Tasks 6 and 2. The Session 23 conclusion gets a bracketed correction (history is not rewritten). In README, "Reproduced baseline (Weis 2022)" became "Baseline in the style of Weis 2022", because their numbers are not reproduced.
- **data/README.md:** `data/processed/` is used (spectra cache), the splits were regenerated on 2026-12-06, the external B/C/D sets exist (so the sentence "B/C/D not yet downloaded" was removed), and the final evaluation has already been run once. The matching outdated line in MILESTONES M1 was fixed too.
- **`configs/weis2022_reference.yaml` TODO:** marked as **partially verified** instead of verified (see decision).
**Decisions (and why):**
- **Deviation from the to-do item "mark the TODO as verified":** only the three best-model AUROCs could be checked (against the abstract). The other per-model values and every AUPRC come from the preprint's Fig. 2 and could not be checked. Marking them as verified would state something that was not checked, so the conservative option was taken: partially verified, and the rest provisional. If the to-do document records that someone checked Fig. 2, a one-line change completes it.
**Results / numbers (with config and seed):**
- None (documentation only).
**Problems / open questions:**
- The exact wording the teammate flagged is unknown (missing document); the corrections may need a second pass against it.
**Files, branches and PRs touched:**
- `docs/MILESTONES.md`, `docs/BITACORA.md`, `README.md`, `data/README.md`, `configs/weis2022_reference.yaml` on `docs/task7-doc-fixes`.
**Concrete next step:**
- Someone with journal access checks Fig. 2 of the published article (per-model AUROC/AUPRC).

### 2026-12-08 · Alfredo · Session 29 · Milestone(s): M2 — Task 1, tuning ablation (untuned vs tuned) on one machine
**Session goal:** Task 1 of the to-do list: how much does equal-effort tuning add over fixed defaults for LR, LightGBM and MLP? Rerun `baseline_tuned` on the Mac and compare fold by fold two runs made on the same machine.
**What was done:**
- Two configs, launched in parallel on the Mac (Apple M5 Pro, 6 performance + 12 efficiency cores; `OMP_NUM_THREADS=1`; scipy 1.18.1, numpy 2.5.5, scikit-learn 1.9.1, lightgbm 4.7.0) from a detached worktree at `9c836fa`: `configs/m2_ablation_untuned.yaml` (the M2 defaults of `baseline_cv.yaml`: LR C=1, LightGBM 300 trees / lr 0.05, MLP 1x256 with early stopping; only change: LR `max_iter` 2000 as in the tuned arm) and `configs/m2_ablation_tuned.yaml` (identical to `baseline_tuned.yaml` except `name`, so `results/baseline_tuned/` from Windows is not overwritten; a test enforces the identity). Same 5 frozen patient-level CV folds inside holdout_train, seed 42. Runtimes: 4 min 20 s and 1 h 15 min. Logs: `logs/session27/task1_*.log` (all runs of this working day were launched from Session 27 and share its log folder).
- New `amr_maldi.ablation` (`paired_fold_differences`, `summarize_differences`; tested) and `scripts/ablation_compare.py`: per-fold differences matched on species/drug/model/fold, refusing runs whose folds differ.
**Decisions (and why):**
- Untuned arm = the project's documented defaults (Session 8), not library defaults: they are what "untuned" meant so far.
- `.gitignore`: `results/**/*predictions.csv` (per-spectrum predictions are never committed; they were not ignored for new result folders).
**Results / numbers (seed 42; tuned minus untuned, mean +- std over 5 paired folds; `results/m2_ablation/untuned_vs_tuned_summary.csv`):**
- **LR gains from tuning:** AUROC +0.022 +- 0.014 (S. aureus), +0.043 +- 0.026 (E. coli), +0.025 +- 0.019 (K. pneumoniae), better in 5/4/5 of 5 folds; AUPRC +0.049 / +0.087 / +0.075 (5/4/5 folds); ECE 0.10-0.17 -> 0.05-0.08 (better in 5/5 folds for every pair).
- **LightGBM and MLP: no meaningful gain in discrimination.** Differences of the 5-fold means: AUROC -0.004 to +0.010, AUPRC -0.006 to +0.008, with the sign changing between folds (AUROC: 2-3 of 5 folds favour tuning; AUPRC: 1-3 of 5). Single folds range from -0.026 to +0.066 AUROC (max: MLP K. pneumoniae, std 0.035) and from -0.055 to +0.060 AUPRC (MLP S. aureus), so the means hide fold-level noise. Calibration: tuned MLP has lower ECE for K. pneumoniae (0.111 -> 0.080, 5/5 folds) and E. coli (0.111 -> 0.105, 4/5 folds). Untuned LightGBM is already the best model (AUROC 0.889 / 0.869 / 0.767). One seed (42); uncertainty is over the 5 paired folds.
- **Mac vs Windows, same `baseline_tuned` config** (`windows_vs_mac_tuned_summary.csv`): LightGBM identical in every fold; 41 of 45 fold x model selections pick the same hyper-parameters (to 6 decimals). In 4 (LR S. aureus/E. coli/K. pneumoniae fold 3, MLP K. pneumoniae fold 3) the inner scores are nearly tied and the two BLAS builds (Accelerate vs OpenBLAS) break the tie differently; the largest AUROC change, 0.013, is one of them (MLP K. pneumoniae fold 3). The MLP refit itself is also not bit-reproducible across BLAS builds: MLP E. coli fold 4 picks the same hyper-parameters on both machines and still differs by 0.009 AUROC / 0.024 AUPRC (the largest AUPRC change; fold 0 by 0.001 AUPRC). AUROC/AUPRC means change by <= 0.005; calibration means move more (ECE -0.017 for MLP K. pneumoniae, +0.009 for LR E. coli; Brier -0.007 for MLP K. pneumoniae). This is the same size as the LightGBM/MLP tuning effect, which is why the ablation compares two runs made on the same machine.
**Problems / open questions:**
- The tuning conclusion applies to these search spaces and budget (8 random configurations, one inner split). All numbers here include the HospitalHygiene (screening) spectra; see the Task 2/6 entries for why that matters.
**Files, branches and PRs touched:**
- `configs/m2_ablation_{untuned,tuned}.yaml`, `src/amr_maldi/ablation.py`, `tests/test_ablation.py`, `scripts/ablation_compare.py`, `results/m2_ablation*/` (CSVs and run_info, no predictions), `logs/session27/task1_*.log`, `.gitignore`, `docs/REPRODUCE.md`, `docs/BITACORA.md`, `docs/MILESTONES.md` on `exp/task1-tuning-ablation`.
**Concrete next step:**
- Poster: report the ablation as "tuning matters for LR (+0.02-0.04 AUROC), not for LightGBM/MLP".

### 2026-12-08 · Alfredo · Session 30 · Milestone(s): M6 — Task 4, importance maps regenerated and main regions marked
**Session goal:** Task 4: run `interpret_run` with `configs/m6_interpret.yaml` without `--site-shortcut`, regenerate `importance.csv` and the importance figures, and mark the main regions.
**What was done:**
- `configs/m6_interpret_mac.yaml` = `configs/m6_interpret.yaml` minus the `pike_gp` entry, plus its own `name` (outputs in `results/m6_interpret_mac/`, so the committed Windows results in `results/m6_interpret/` are not overwritten). Deviation from the plan of using `m6_interpret.yaml` as is: PIKE-GP predicts NaN on this Mac (scipy 1.18.1 Accelerate defect, Session 27), so we do not run it in new experiments until the environment is fixed. PIKE-GP only enters the mass-shift analysis (`shift.csv`). Run without `--site-shortcut` (no B/C/D spectra read) from a detached worktree at `8486975`: exit 0, 2 h 33 min (`logs/session27/task4_interpret.log`).
- **Reproducibility vs Windows (Session 25 rerun):** `sanity.csv`, `stability.csv`, `peak.csv` are identical; `explanation_stability.csv` is identical to float precision (max difference 1e-15); `shortcut.csv` differs by <= 0.00015 AUROC; `shift.csv` is identical for LightGBM, within 0.0001 for LR and 0.003 for MLP, and differs by up to 0.11 AUROC for the 1D-CNN (torch CPU kernels are not reproducible across platforms). So all M6 numbers in MILESTONES stay valid.
- New `amr_maldi.importance_regions` (`merge_bins`, `top_regions`, `add_consensus`, `main_regions`, `region_auroc`; tested) and `scripts/mark_importance_regions.py`. For each pair and method, the top-20 bins (real labels, mean normalised importance over the 5 folds) are merged into regions (gaps of <= 2 bins). Each region gets: summed importance under real and permuted labels (`ratio_real_vs_permuted`, inf when L1 gives it zero weight under permuted labels), fold signal-to-noise of its peak bin, consensus (the other method also has a top-20 bin within +-2 bins), and, with `--workstation-check`, univariate AUROCs on holdout_train: R vs S on all spectra, R vs S on clinical spectra only (workstation != HospitalHygiene), and HospitalHygiene vs other spectra. Figures: `figures/importance_regions_{pair}.png`.
**Decisions (and why):**
- Regions are read with a stated, hand-set heuristic (not tuned). With hh = |AUROC_HH - 0.5| and clin = |AUROC_R/S among clinical spectra - 0.5|: "tracks screening (HospitalHygiene)" if hh >= 0.2 and clin < 0.05; "mixed (screening and clinical R/S)" if hh >= 0.2 and clin >= 0.05 (possible confounding: prevalence differs by workstation); "R/S signal in clinical spectra" if hh < 0.2 and clin >= 0.05; otherwise "unclear". The AUROCs are in-sample (computed on the same holdout_train spectra whose CV importance selected the regions), so they are optimistic. The region reading is a hypothesis check, not an identification of proteins.
- Committed figures (importance and region figures, < 150 KB each) as an exception for the poster, as in Session 26; `importance.csv` (6.8 MB) is not committed.
**Results / numbers (seed 42; development data only; `results/m6_interpret_mac/main_regions.csv`):**
- Sanity unchanged: val AUROC real 0.85 / 0.78 / 0.88 vs permuted 0.53 / 0.48 / 0.48 (E. coli / K. pneumoniae / S. aureus); real vs permuted top-k overlap 0.02-0.08.
- **Many top regions sit at the low-mass edge (m/z ~2020-2240 and ~2590) and track the screening samples, not resistance.** E.g. m/z 2136-2142 and 2151-2157 are top regions in both E. coli and K. pneumoniae, found by both methods: they separate HospitalHygiene spectra (AUROC 0.75-0.79) but have no R/S signal among clinical spectra (0.46-0.53). For S. aureus, LightGBM's top region m/z 2064 (and 2166) separates HospitalHygiene with AUROC 0.13 / 0.11 (lower intensity in screening spectra) and has none among clinical spectra (0.49 / 0.50). Of the summed importance of the top-10 regions, regions that track screening hold 47% / 30% (E. coli, LightGBM-SHAP / L1-LR), 62% / 57% (K. pneumoniae) and 43% / 6% (S. aureus).
- **Regions with R/S signal among clinical spectra** (candidates, in-sample AUROCs, to check with domain knowledge): E. coli m/z ~11782 (clinical AUROC 0.62-0.63) and ~8446-8452 (0.64-0.67), both methods, and ~8502-8506 (0.35-0.37, lower intensity in R); K. pneumoniae ~4912 (0.60-0.61), ~5416 (0.58 L1-LR; 0.55 LightGBM at 5410) and ~4344 (LightGBM rank 2, both methods, 0.38-0.39: lower intensity in R); S. aureus ~5002 (0.57), ~5526 (0.64). **Mixed:** S. aureus ~2854-2856 (both methods) has clinical AUROC 0.63-0.65 but also separates HospitalHygiene (0.74-0.75); it holds 17% / 10% of top-10 importance (LightGBM / L1-LR). The PSM-mec check (m/z ~2415) is unchanged: S. aureus L1-LR region 2406-2412 ranks 3rd, clinical AUROC 0.53 (weak).
**Problems / open questions:**
- The heuristic thresholds are arbitrary; the reading should be confirmed by the retrained no-HospitalHygiene variant of the Weis protocol (Session 31) and by a microbiologist.
- Interpretation of every earlier M6 importance claim is affected: part of what the models use is a screening-sample signature.
**Files, branches and PRs touched:**
- `configs/m6_interpret_mac.yaml`, `src/amr_maldi/importance_regions.py`, `tests/test_importance_regions.py`, `scripts/mark_importance_regions.py`, `results/m6_interpret_mac/` (CSVs, run_info, importance and region figures), `logs/session27/task4_interpret.log`, `docs/REPRODUCE.md`, `docs/BITACORA.md`, `docs/MILESTONES.md` on `exp/task4-interpret-importance`.
**Concrete next step:**
- Poster: use the region figures with the "(HH)" reading; do not present low-mass regions as resistance markers.

### 2026-12-08 · Alfredo · Session 31 · Milestone(s): M2 — Task 6, Weis 2022 evaluation protocol inside holdout_train
**Session goal:** Task 6: re-run the evaluation protocol of Weis et al. (2022) on our development data (10 patient-level 80/20 splits inside holdout_train, LR and LightGBM) to see whether the protocol explains why our CV numbers are higher than the published ones (Session 20).
**What was done:**
- New `amr_maldi.weis_protocol` (tested, 11 tests): `outer_splits` (10 x `splits.stratified_group_holdout`, test_size 0.2, seeds 42..51, grouped by patient), `expand_grid`, `select_params` (grid search scored by AUROC over 5 inner folds from `splits.stratified_group_cv_on_train`; configurations that error get NaN, like `GridSearchCV(error_score=nan)`), `build_weis_model` (`class_weight="balanced"`; LR with scaler none / StandardScaler), optional `filter_workstations` (reads the DRIAMS-A strat CSVs; raises on unknown codes) and `run_weis_protocol`. Outputs: `per_split.csv`, `summary.csv` (mean +- std over the 10 splits), `grid_scores.csv`, `run_info.json`; `predictions.csv` is not committed.
- Protocol taken from the authors' public code (github.com/BorgwardtLab/maldi_amr, `amr_maldi_ml/models.py`, read 2026-12-08). Two variants, same code and grid: **(a)** `configs/weis_protocol.yaml`, all holdout_train spectra; **(b)** `configs/weis_protocol_no_hygiene.yaml`, spectra of workstation `HospitalHygiene` removed **before** splitting (the authors' code applies `DRIAMSBooleanExpressionFilter('workstation != HospitalHygiene')`): 312 / 516 / 177 spectra removed (S. aureus / E. coli / K. pneumoniae).
- Runs from a detached worktree at `0bcc3a5`, sequentially, `OMP_NUM_THREADS=1`, 12 jobs: (a) exit 0, 2 h 37 min; (b) exit 0, 1 h 35 min (logs `logs/session27/task6_weis_protocol.log`, `task6_weis_protocol_no_hygiene.log`).
**Decisions (and why):**
- **Grid reduced** (to-do item: reduce if > 3 h). A parallel benchmark estimated the authors' full grid at > 10 h per variant. LR keeps the authors' full grid (30 configurations) but uses lbfgs (l2 / none) and liblinear (l1) instead of saga (same penalised objective up to liblinear's penalised intercept; saga with max_iter 500 did not converge in the benchmark). LightGBM: boosting_type {gbdt, goss}, n_estimators {50, 200}, learning_rate {0.01, 0.1, 1} = 12 of the authors' 112 configurations (`rf` always fails without bagging parameters in the authors' grid; `dart` was the most expensive; learning rates >= 10 are degenerate). A first launch with n_estimators {25, 50, 100, 200} measured ~8-9 min per outer split and was stopped (`logs/session27/task6_weis_protocol_ABORTED_grid24.log`). Selected LightGBM settings were almost always n_estimators 200 (the authors' maximum too) and learning_rate 0.1 (interior).
- Inner CV folds grouped by patient (project rule; the authors pass `cv=5`, not grouped). Conservative: can only lower our numbers.
- Development data only: holdout_train (2015-2018 spectra, the patient-level random holdout used by every M2 CV run); `holdout_test`, `temporal_test` and B/C/D partitions not read. The 2018 strat CSV is read only for the `workstation` of holdout_train codes.
**Results / numbers (AUROC / AUPRC, mean +- std over 10 splits; seed 42):**

| Pair | Model | (a) all spectra | (b) without HospitalHygiene | Weis 2022 |
|---|---|---|---|---|
| S. aureus / oxacillin | LightGBM | 0.881 +- 0.032 / 0.783 +- 0.047 | 0.777 +- 0.036 / 0.400 +- 0.045 | 0.80 / 0.49 |
| | LR | 0.886 +- 0.032 / 0.753 +- 0.055 | 0.793 +- 0.049 / 0.415 +- 0.089 | 0.75 / 0.37 |
| E. coli / ceftriaxone | LightGBM | 0.857 +- 0.024 / 0.739 +- 0.045 | 0.723 +- 0.053 / 0.284 +- 0.084 | 0.74 / 0.30 |
| | LR | 0.828 +- 0.016 / 0.676 +- 0.044 | 0.722 +- 0.066 / 0.270 +- 0.081 | 0.70 / 0.24 |
| K. pneumoniae / ceftriaxone | LightGBM | 0.777 +- 0.030 / 0.598 +- 0.053 | 0.615 +- 0.058 / 0.180 +- 0.047 | 0.67 / 0.24 |
| | LR | 0.797 +- 0.052 / 0.610 +- 0.093 | 0.613 +- 0.056 / 0.177 +- 0.055 | 0.68 / 0.26 |

- Test-split prevalence: (a) 19.1 / 20.8 / 15.7 %; (b) 9.2 / 10.1 / 9.6 % (S. aureus / E. coli / K. pneumoniae). Weis 2022 values are those in `configs/weis2022_reference.yaml` (partially verified, Session 28).
- **(a) ~ our M2 CV** (tuned CV: 0.885 / 0.796, 0.869 / 0.753, 0.772 / 0.598 for LightGBM): the protocol itself (splits, AUROC grid search, balanced class weights) does **not** explain the gap with Weis 2022.
- **(b) lands at the published level** for S. aureus and E. coli (within ~0.05 AUROC and 0.09 AUPRC, above and below), and below it for K. pneumoniae (-0.06 to -0.07 AUROC, -0.06 to -0.08 AUPRC). Removing the screening spectra halves the prevalence and lowers AUROC by 0.09-0.18 and AUPRC by 0.34-0.46. **Provisional conclusion:** the gap with Weis 2022 is explained mainly by the HospitalHygiene (screening) spectra that our data keep and the authors exclude; the remaining K. pneumoniae difference is not explained (the Weis 2022 numbers come from all DRIAMS-A years, label rules may differ; not verified).
- Calibration is poor with balanced class weights (no unweighted comparison run; ECE of LR 0.11-0.20 in (a), 0.15-0.36 in (b)); sensitivity at 90% specificity falls from 0.56-0.74 (a) to 0.20-0.53 (b).
**Problems / open questions:**
- **All earlier headline numbers (M2-M5, including the final 2018 and B/C/D evaluation) include screening spectra and are likely optimistic for clinical isolates.** This is a limitation to state on the poster; no test set is re-evaluated (rule). Consistent with Task 4 (Session 30): top importance regions track the screening samples.
- Reduced LightGBM grid and solver swap (documented above and in the configs).
- Logs of this session are in `logs/session27/` (the folder of the whole working session that started with Session 27).
- HospitalHygiene share of holdout_train: 10.4% / 13.1% / 7.6% (S. aureus / E. coli / K. pneumoniae), 97-98% resistant, 48-58% of resistant labels.
**Files, branches and PRs touched:**
- `src/amr_maldi/weis_protocol.py`, `tests/test_weis_protocol.py`, `configs/weis_protocol.yaml`, `configs/weis_protocol_no_hygiene.yaml`, `results/weis_protocol/`, `results/weis_protocol_no_hygiene/`, `logs/session27/task6_*.log`, `docs/REPRODUCE.md`, `docs/BITACORA.md`, `docs/MILESTONES.md` on `exp/task6-weis-protocol`.
**Concrete next step:**
- Task 2: differences table with Weis 2022 using (a), (b) and the subset scoring.

### 2026-12-08 · Alfredo · Session 32 · Milestone(s): M2 — Task 2, differences with Weis 2022
**Session goal:** Task 2: a table of the differences between our evaluation and Weis et al. (2022), and a conclusion sentence on why our development numbers are higher (Session 20).
**What was done:**
- Read the authors' public code (github.com/BorgwardtLab/maldi_amr: `amr_maldi_ml/models.py`, `utilities.py`, `curves_per_species_and_antibiotic.py`) and the abstract (PMID 35013613). The full text and Fig. 2 were not accessible (not open access, not in PMC).
- **Key difference found:** the authors' code filters DRIAMS-A with `workstation != HospitalHygiene` (screening samples). Our splits keep them: 312 / 516 / 177 spectra of holdout_train (10.4% / 13.1% / 7.6%; S. aureus / E. coli / K. pneumoniae), **97-98% resistant**, 53% / 58% / 48% of all resistant labels.
- New `amr_maldi.subset_eval` (`workstations`, `subset_fold_metrics`; tested) and `scripts/hygiene_subset_check.py`: scores the out-of-fold CV predictions of Task 1 (PR #20; `m2_ablation_untuned`, `m2_ablation_tuned`) on all validation spectra and on the non-HospitalHygiene ones, without retraining. Reads only the `code` and `workstation` columns of the strat CSVs (all codes of each year file, no labels) and keeps the development codes.
- `results/weis_comparison/differences.md`: setup table (site and years, sample filter, prevalence, labels, outer evaluation, model selection, class weights, LR and LightGBM grids, MLP, calibration; each row says whether its effect was tested) and a numbers table with five columns: (1) our M2 CV, (2) the same predictions scored without HospitalHygiene, (3) Weis protocol on all spectra (Task 6a), (4) Weis protocol retrained without HospitalHygiene (Task 6b), (5) Weis 2022.
**Decisions (and why):**
- The conclusion is labelled **provisional**: the article's full text could not be read, Fig. 2 values come from the preprint (`configs/weis2022_reference.yaml`, partially verified in Session 28; PR #19), label rules may differ, our development set is an 80% patient holdout of DRIAMS-A 2015-2018 while theirs is the whole filtered DRIAMS-A, and the Task 6 LightGBM grid was reduced.
- No test set is re-evaluated to measure the effect on final numbers (rule); the effect is stated as a limitation.
**Results / numbers (development data only: holdout_train, DRIAMS-A 2015-2018; holdout_test, temporal_test and B/C/D not read; mean +- std over folds):**
- Tuned M2 CV, LightGBM, all spectra vs without HospitalHygiene (no retraining): S. aureus 0.885 / 0.796 -> 0.780 / 0.412; E. coli 0.869 / 0.753 -> 0.750 / 0.299; K. pneumoniae 0.772 / 0.598 -> 0.637 / 0.213 (AUROC / AUPRC). Weis 2022: 0.80 / 0.49, 0.74 / 0.30, 0.67 / 0.24. Over all models and pairs, AUROC drops by 0.09-0.18 and AUPRC by 0.31-0.46 (columns 1-2 and 3-4).
- Weis protocol (Session 31, PR #22): (3) ≈ (1); (4) within ~0.05 AUROC / 0.09 AUPRC of Weis 2022 for S. aureus and E. coli, 0.06-0.07 AUROC below for K. pneumoniae.
- **Conclusion (provisional):** our development numbers are higher than Weis 2022 mainly because our data keep the HospitalHygiene screening spectra, which the authors exclude; with their protocol on all spectra we reproduce our numbers, and without those spectra we land at the published level for S. aureus and E. coli.
**Problems / open questions:**
- **All earlier headline numbers (M2-M5, final 2018 and B/C/D evaluation) include screening spectra** and are likely optimistic for clinical isolates. The team should decide whether to rebuild the splits without HospitalHygiene for future work (not done: splits are frozen; needs team agreement).
- Our MLP stays below Weis's MLP without screening spectra (not re-run with their protocol).
**Files, branches and PRs touched:**
- `src/amr_maldi/subset_eval.py`, `tests/test_subset_eval.py`, `scripts/hygiene_subset_check.py`, `results/weis_comparison/{differences.md,hygiene_subset_per_fold.csv,hygiene_subset_summary.csv}`, `docs/REPRODUCE.md`, `docs/BITACORA.md`, `docs/MILESTONES.md` on `exp/task2-weis-differences`.
**Concrete next step:**
- Poster: state the HospitalHygiene limitation next to every headline number; team decision on splits without screening spectra.

### 2026-12-09 · Alfredo · Session 33 · Milestone(s): M8 — summary of the working session
**Session goal:** close the working session of 2026-12-08/09 (Sessions 27-32) with a summary in `docs/MILESTONES.md`: poster numbers per task, open PRs and what remains pending or provisional.
**What was done:**
- Added the section "Summary of the working session of 2026-12-08/09" to `docs/MILESTONES.md` and a pointer in "Current state". Open PRs: #18 (scipy pin, PIKE-GP NaN), #19 (Task 7), #20 (Task 1), #21 (Task 4), #22 (Task 6), #23 (Task 2); none merged.
**Decisions (and why):**
- **Merges done by Alfredo (2026-12-09)**, an exception to the rule "never merge your own PR": #18 -> #19 -> #20 -> #21 -> #22 -> #23 -> #24, each after updating the branch with `main`, re-running pytest and ruff locally and waiting for green CI. Conflicts were only in `docs/BITACORA.md` (entries kept from both sides, sorted by session), `docs/MILESTONES.md` (both sides' edits kept; the duplicate "Limitation found" line merged into one) and `.gitignore` (main's broader `results/**/*predictions.csv` kept). After the merges, stale "pending merge" notes were removed.
- Kept the summary in a separate docs PR from `main` so each task PR stays focused; numbers are copied from the task PRs' logbook entries (Sessions 27-32).
**Results / numbers:**
- See the summary section; main finding: HospitalHygiene screening spectra explain most of the gap with Weis 2022 (provisional) and inflate all earlier headline numbers (limitation).
**Problems / open questions:**
- Tasks 3 and 5 not done (to-do document missing). Team decision pending on HospitalHygiene in the splits.
**Files, branches and PRs touched:**
- `docs/MILESTONES.md`, `docs/BITACORA.md` on `docs/session-summary`.
**Concrete next step:**
- Review and merge PRs #18-#23 in that order; decide on HospitalHygiene; poster.

### 2026-12-09 · Alfredo · Session 34 · Milestone(s): M0/M3 — PR #18 fix verified on the Mac
**Session goal:** verify that the scipy pin of this PR fixes PIKE-GP on the Mac (pending item of Session 27).
**What was done:**
- Fresh virtual environment (outside the repo) with the same package versions as the project `.venv` except `scipy<1.18` (resolved to scipy 1.17.1, macOS arm64 wheel), project installed from this branch. The main `.venv` was not touched.
- Full test suite with `OMP_NUM_THREADS=1`: **258 passed, 0 failed** (log `logs/session27/fix18_verify.log`, not committed).
- Contrast on the same branch: with scipy 1.18.1 (project `.venv`), `tests/test_linalg_backend.py` fails in 3 cases (n = 33, 80, 200 with `lower=True`; n = 16 and `lower=False` pass) and `test_pike_gp_fits_and_separates` fails (4 failures); with scipy 1.17.1, all 9 pass.
**Decisions (and why):**
- Verified in a separate environment so the environment used by the session's experiments stays as it was.
**Results / numbers:**
- scipy 1.17.1: 258/258 tests pass on Apple Silicon (Accelerate); the pin is sufficient.
**Problems / open questions:**
- None. After merging, each Mac user runs `pip install -e ".[dev]"` to downgrade scipy.
**Files, branches and PRs touched:**
- `docs/BITACORA.md` on `fix/scipy-cholesky-macos` (PR #18).
**Concrete next step:**
- Merge #18 first (other PRs' tests then pass on Macs).

### 2026-12-12 · Javier · Session 35 · Milestone(s): M8 — poster figures reproducible from the repository
**Session goal:** every figure of the A0 poster can be redrawn from this repository.
**What was done:**
- Added `scripts/make_poster_figures.py`: draws the eight poster figures from committed CSVs only (no DRIAMS data, no test set re-evaluated). Mapping panel -> file -> source CSV in `docs/REPRODUCE.md`, Section 4; README step 4.
- `results/poster/` added to `.gitignore` (figures are not versioned, as for the other results).
**Decisions (and why):**
- One script with no new computation: it only reads saved summaries, so it cannot change any reported number.
**Results / numbers:**
- Figures match the poster: LightGBM practice/2018/B/C/D AUROCs, adaptation means over five models, median abstention coverage (8/16/88 % at hospital A 2018, 4/8/93 % elsewhere), top-50 overlaps (52-73 % same method, 38-48 % between methods, 4-7 % with shuffled labels).
**Problems / open questions:**
- Panel 2 counts per pair need DRIAMS (`scripts/label_counts.py`).
**Files, branches and PRs touched:**
- `scripts/make_poster_figures.py`, `docs/REPRODUCE.md`, `README.md`, `.gitignore`, `docs/BITACORA.md` on `feat/poster-figures`.
**Concrete next step:**
- Review and merge; regenerate the figures once before printing the poster.

### 2026-12-12 · Alfredo · Session 36 · Milestone(s): M8 — README and docs aligned with the final poster
**Session goal:** apply Javier's review of the README and docs against the assignment and the final poster before submission.
**What was done:**
- Applied `feat/poster-figures` (Session 35) and checked that `scripts/make_poster_figures.py` writes the eight poster figures from the committed CSVs.
- README: removed the RQs we did not do (a, b, e); Methods now state what was done (1D-CNN and PIKE-GP with the same tuning budget, tuned vs default ablation: only LR gains); new 4.1 explains the gap with Weis 2022 by the `HospitalHygiene` screening swabs, as on the poster; Interpretability lists what was done (SHAP vs L1-LR, permuted-label control, m/z 2415 for MRSA, hospital and year shortcuts) and what is missing (deletion test, sample-type test); new Section 6 with the answers to RQ-c and RQ-d and the warning that every number includes the screening swabs; full team names; "Initial pairs" -> "Pairs". Later sections renumbered.
- `docs/GUIDE.md` title: MLSalud -> MLHealth.
- Logbook: reworded entries that referred to chat instructions or summaries (Sessions 27, 28, 30, 31) and marked `scripts/run_dev_chain.ps1` as removed (Sessions 16, 23). No numbers changed.
**Decisions (and why):**
- README numbers are copied from the poster (and its committed CSVs); no experiment was rerun and no test set was read.
**Files, branches and PRs touched:**
- `README.md`, `docs/GUIDE.md`, `docs/BITACORA.md` on `feat/poster-figures`.
**Concrete next step:**
- Merge before the deadline (13 Dec, 23:59) and check that the poster link github.com/alfredoesti/MLHealth shows the final README.
