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
