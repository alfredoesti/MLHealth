# Milestones

They replace the weekly calendar. Progress in order; M3-M6 may overlap between people. Every milestone has a verifiable "done when" criterion.

## Current state (update at the end of every session)

- **Last completed milestone:** M1-M6 complete; single pre-registered final evaluation run once on 2026-12-07/08 from `e8cc52b` (logbook Session 25). M0 open items: branch protection and team names.
- **In progress:** M8 delivery (poster, final README). M5 calibration and risk-coverage figures are in `results/m5_trust/figures/` (Session 26). The experimental part is closed: **no further test-set evaluation is allowed.**
- **Exact next step:** (1) build the A0 poster from `results/m4_final/` (2018 and B/C/D tables, `prevalence_matched.csv`), `results/m4_adaptation_hospital/`, `results/m5_trust/` + `final_*_abstention.csv`, `results/m6_interpret/` (commands in `docs/REPRODUCE.md`); (2) final README; (3) check the Weis 2022 published values when the article is accessible (Session 23).
- **Data location:** DRIAMS-A is at `MLSALUD_DATA_DIR` (set to `D:\DRIAMS`). **Not in `data/raw/`.** Download from Dryad doi:10.5061/dryad.bzkh1899q and set the env var. Binned spectra are one file per spectrum: `binned_6000/{year}/{code}.txt`.
- **Splits:** grouped by numeric patient base across years (Session 16); every result in `results/` uses these splits.
- **Blockers / pending decisions:** per-spectrum final predictions were deleted after PR #15 (logbook Session 25): `prevalence_matched.csv` and any new analysis of final predictions cannot be recomputed without a forbidden rerun; `patient_base` turns `nan_{year}_{species}` patient numbers into one group per species-year (no effect on the 3 pairs; fix before adding pairs or multi-task); S. aureus/Oxacillin at DRIAMS-D: not available (no oxacillin or cefoxitin results at D; Session 21).
- **Working session 2026-12-08/09:** see the summary section below (open PRs #18-#23, poster numbers, HospitalHygiene limitation, pending items).
- **Last updated:** 2026-12-09 · Alfredo

---

## Summary of the working session of 2026-12-08/09 (Sessions 27-33, Mac)

Development data only (holdout_train and the temporal development frame); no test, 2018 test or B/C/D partition read (Sessions 31-32 read only the `code` and `workstation` columns of the DRIAMS-A strat CSVs, no labels, keeping development codes); splits not regenerated; `results/m4_final/` untouched; PIKE-GP not used in new runs. One branch and PR per task, review before each PR, **nothing merged**.

**Open PRs (suggested merge order):** #18 (scipy pin) -> #19 (Task 7 docs) -> #20 (Task 1) -> #21 (Task 4) -> #22 (Task 6) -> #23 (Task 2) -> this PR. All append to `docs/BITACORA.md`: expect append-only conflicts (keep both sides, in session order).

**Poster numbers per task (mean over folds/splits; AUROC / AUPRC):**
- **PIKE-GP NaN on the Mac (PR #18, Session 27):** cause = scipy 1.18.1 + Accelerate `cholesky(lower=True)` leaves the upper triangle uncleared for n >= 33, so the GP latent variance goes negative. Fix proposed: `scipy<1.18` on macOS + a backend test. Not a code bug in `models/pike.py`.
- **Task 7, doc fixes (PR #19, Session 28):** "up to 200 spectra", Weis explanation, `data/README.md`; `configs/weis2022_reference.yaml` marked **partially** verified (full text not accessible).
- **Task 1, tuning ablation (PR #20, Session 29):** tuning matters for LR: AUROC +0.022 / +0.043 / +0.025, AUPRC +0.049 / +0.087 / +0.075, ECE 0.10-0.17 -> 0.05-0.08 (S. aureus / E. coli / K. pneumoniae); LightGBM and MLP: 5-fold mean differences within +-0.01. Mac vs Windows `baseline_tuned`: AUROC/AUPRC means within 0.005, LightGBM identical, 41/45 selections identical.
- **Task 4, interpretability (PR #21, Session 30):** M6 rerun on the Mac without PIKE-GP reproduces the Windows sanity/stability/peak results exactly. Many top importance regions (m/z ~2020-2240 and ~2590) **track HospitalHygiene screening spectra, not resistance** (30-62% of top-10 importance for E. coli / K. pneumoniae). Candidate regions with R/S signal among clinical spectra (in-sample, hypotheses): E. coli ~11782, ~8450; K. pneumoniae ~4912, ~5416, ~4344; S. aureus ~5002, ~5526. Figures: `results/m6_interpret_mac/figures/importance_regions_*.png`.
- **Task 6, Weis protocol (PR #22, Session 31; reduced LightGBM grid):** (a) all spectra: LightGBM 0.881 / 0.783, 0.857 / 0.739, 0.777 / 0.598 (= our CV level); (b) without HospitalHygiene: LightGBM 0.777 / 0.400, 0.723 / 0.284, 0.615 / 0.180; LR 0.793 / 0.415, 0.722 / 0.270, 0.613 / 0.177. Weis 2022: LightGBM 0.80 / 0.49, 0.74 / 0.30, 0.67 / 0.24; LR 0.75 / 0.37, 0.70 / 0.24, 0.68 / 0.26 (from `configs/weis2022_reference.yaml`; per-model values and AUPRCs not verified against the article, Session 28).
- **Task 2, differences with Weis 2022 (PR #23, Session 32):** table in `results/weis_comparison/differences.md`. **Provisional conclusion:** our development numbers are higher than Weis 2022 mainly because our splits keep the DRIAMS-A `HospitalHygiene` screening spectra (10.4% / 13.1% / 7.6% of holdout_train, 97-98% resistant, 48-58% of resistant labels), which the authors exclude.

**Pending or provisional:**
- **Provisional:** the HospitalHygiene explanation (Weis full text not read; K. pneumoniae still 0.06-0.07 AUROC below Weis after removing them, not explained). **Limitation for the poster:** every headline number (M2-M5, final 2018 and B/C/D evaluation) includes screening spectra and is likely optimistic for clinical isolates. **Team decision needed:** rebuild splits without HospitalHygiene for future work? (No test set may be re-evaluated.)
- **Provisional:** the importance-region reading (hand-set thresholds, in-sample AUROCs; needs a microbiologist).
- **Tasks 3 and 5 not done:** the teammate's local to-do document was not on the Mac, so their content is unknown.
- After merging #18 on a Mac: `pip install -e ".[dev]"` to downgrade scipy, then `test_pike_gp_fits_and_separates` should pass (not verified here, to keep the running experiments' environment stable).
- Cross-platform reproducibility (Windows vs Mac): LightGBM is identical; LR/MLP differ by <= 0.005 in AUROC/AUPRC means (BLAS tie-breaks between near-tied configurations, MLP refits not bit-reproducible); the 1D-CNN differs by up to 0.11 AUROC in the mass-shift analysis.
- Task 6 LightGBM grid is 12 of the authors' 112 configurations (3 h limit), LR solver swapped (lbfgs/liblinear for saga).

## M0 · Scaffolding
- [x] Repo with README, rules, CI, logbook, milestones
- [ ] `main` protected and teammates added as collaborators
- [ ] Team names/areas filled in the README
**Done when:** all 4 can clone, run `make check` green and open a test PR.

## M1 · Data and frozen splits
- [x] DRIAMS-A loaded (maldi-learn not used — numpy<2 requirement conflicts with shap/contourpy; pandas used instead, documented in pyproject.toml and BITACORA)
- [x] EDA: patients, replicates, years, prevalence per pair (notebooks/01_eda.ipynb + logbook)
- [x] Labelling rules fixed (R=1, S=0, I→1, discard -/NaN/mixed; implemented in labels.py). INTRINSIC_RESISTANCE completed from EUCAST Expected Resistant Phenotypes v1.2 (Session 21).
- [x] Patient-level splits (CV) + temporal split stored in `data/splits/` (3 pairs; seed 42; generated by scripts/generate_splits.py)
- [x] Test set frozen and documented (data/README.md); anti-leakage tests pass (tests/test_splits_real.py, 86 tests total)
- [x] Hospital split function (hospital_split in splits.py) implemented and tested; no files generated (B/C/D not downloaded — pending team action)
**Done when:** `pytest` shows zero patient overlap between train/val/test and the splits are in the repo.

## M2 · Evaluation pipeline and reproduced baseline
- [x] Shared evaluation (AUROC, AUPRC, sens@spec, ECE, Brier, mean +- std) — `evaluation.py` + `run.py`, CV folds inside holdout_train only
- [x] LR, LightGBM and MLP on binned spectra for the 3 pairs, with equal-effort nested tuning (`configs/baseline_tuned.yaml`, 8 random configurations per method, selection by inner AUPRC). Rerun on the regenerated splits (2026-12-06, Session 17): LightGBM best of the three, AUROC 0.885 / 0.869 / 0.772, AUPRC 0.796 / 0.753 / 0.598 (S. aureus / E. coli / K. pneumoniae; mean over 5 CV folds)
- [x] Comparison with Weis 2022 (`results/weis_comparison/`, Session 20): ours higher by +0.01 to +0.13 AUROC and +0.18 to +0.45 AUPRC; no leakage found (Session 23) and not a year shortcut (Session 22); most likely the reference values or the evaluation scheme (the reference numbers come from the preprint and could not be checked against the published article)
**Done when:** a `results/baseline_tuned/` table regenerates with a single command (`python -m amr_maldi.run --config configs/baseline_tuned.yaml`, ~3 h on 16 CPUs).

## M3 · Additional methods (>=2)
- [x] Method A: 1D-CNN (`models/cnn.py`) with the same tuning effort as the baselines — AUROC 0.820 / 0.747 / 0.722, AUPRC 0.679 / 0.597 / 0.420 (regenerated splits), weakest method
- [x] Method B: PIKE-style heat-kernel GP (`models/pike.py`) — AUROC 0.902 / 0.859 / 0.804, AUPRC 0.799 / 0.729 / 0.644 (regenerated splits), on par with LightGBM (best on K. pneumoniae), best Brier on all pairs and lower ECE than LightGBM
- [x] Justification of the choice against the problem (shift tolerance for RQ-c, probabilistic output for RQ-d; logbook Session 9)
**Done when:** both methods run from YAML on the shared pipeline (`python -m amr_maldi.run --config configs/m3_tuned.yaml`, ~3 h on 16 CPUs).

## M4 · RQ-c · Temporal and cross-hospital generalisation
- [x] Train on early years -> test on the final year (all methods) — development 2015-2016 -> 2017 (Session 22); **final 2018** (train 2015-2017, `results/m4_final/final_temporal.csv`): AUROC S. aureus 0.81-0.87, E. coli 0.83-0.86, K. pneumoniae 0.74-0.79 (LR/LightGBM/MLP/PIKE-GP; 1D-CNN 0.59-0.73): kept in time for E. coli and K. pneumoniae, small AUROC drop for S. aureus vs 2017 (Session 25)
- [x] Train on DRIAMS-A -> test on B/C/D — `results/m4_final/final_external.csv`: clear loss (e.g. E. coli@C 0.61-0.64, S. aureus@C 0.62-0.64, K. pneumoniae 0.34-0.65 vs CV 0.74-0.90); loss persists after prevalence matching (`prevalence_matched.csv`); low power S. aureus@B, K. pneumoniae@B; S. aureus@D not available
- [x] What is lost and why; simple adaptation — spectra identify the hospital with AUROC 0.995-1.000 (`results/m6_interpret/site_shortcut.csv`); `pooled` adaptation with 200 site spectra recovers part of the loss where transfer is poor (K. pneumoniae@C 0.50 -> 0.71, E. coli@C 0.62 -> 0.71), little or no gain at D (`results/m4_adaptation_hospital/`)
**Done when:** a degradation figure/table per method with uncertainty exists.

## M5 · RQ-d · Calibration and abstention
- [x] Reliability diagrams, ECE, Brier; recalibration (temperature scaling / isotonic / Platt) — development (`results/m5_trust/`): ECE 0.07 -> ~0.04 in CV and 0.11 -> 0.04-0.05 on 2017; temperature keeps AUPRC and slope ~1
- [x] Coverage-risk curve — development (Session 22) and final (`results/m4_final/final_*_abstention.csv`): low coverage at strict targets (median 4-16%); among rows with calls, false-resistant target met in 11/18 rows in 2018 but 3/95 at the external sites: not safe across sites without local recalibration
**Done when:** a coverage-error figure per method and pair exists.

## M6 · Interpretability (>=2 analyses)
- [x] Global importance over m/z regions (SHAP/permutation); agreement across methods and folds — fold-to-fold top-k overlap LightGBM-SHAP 0.57-0.82, L1-LR 0.47-0.65; LR vs LightGBM 0.38-0.48 (`results/m6_interpret/stability.csv`)
- [x] m/z ~ 2415 peak in MRSA — weak support only: univariate AUROC 0.53, ranks 63-398/6000 (permuted 517-2935) (`peak.csv`)
- [x] Stability under mass shifts + shortcut test (hospital/year) — 1-bin (3 Da) shift: mean AUROC about -0.02 to -0.04, explanations change strongly (cosine 0.15-0.36); year AUROC 0.94-0.98 (does not inflate M4, Session 22); hospital AUROC 0.995-1.000
- [x] Sanity checks (random model / permuted labels) — val AUROC 0.78-0.89 real vs 0.48-0.53 permuted; real vs permuted top-k overlap 0.02-0.08 (`sanity.csv`, `stability.csv`)
**Done when:** every explanation is either validated or discarded with evidence.

## M7 · Optional
- [ ] RQ-a representation · [ ] RQ-b multi-task · [ ] RQ-e low data

## M8 · Delivery
- [ ] A0 poster (clinical question, data, methods, results, interpretability, limitations)
- [x] `docs/REPRODUCE.md`: every figure/table -> config -> command
- [ ] Final README, clean repo, everyone can explain any part
**Done when:** a clean clone reproduces the poster figures.
