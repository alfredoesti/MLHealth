# Milestones

They replace the weekly calendar. Progress in order; M3-M6 may overlap between people. Every milestone has a verifiable "done when" criterion.

## Current state (update at the end of every session)

- **Last completed milestone:** M0 (except branch protection and team names); M1 PR 1/2 open
- **In progress:** M1 PR 2/2 (feat/m1-frozen-splits — splits generation)
- **Exact next step:** Merge PR 1 (feat/m1-data-foundations), then PR 2 (feat/m1-frozen-splits), then start M2.
- **Data location:** DRIAMS-A is at `MLSALUD_DATA_DIR` (set to `D:\DRIAMS`). **Not in `data/raw/`.** Download from Dryad doi:10.5061/dryad.bzkh1899q and set the env var.
- **Blockers / pending decisions:** team must review INTRINSIC_RESISTANCE list in `labels.py`; team must decide on grouping by numeric patient base across years (currently uses full patient_no which already encodes year).
- **Last updated:** 2026-11-28 · Alfredo

---

## M0 · Scaffolding
- [x] Repo with README, rules, CI, logbook, milestones
- [ ] `main` protected and teammates added as collaborators
- [ ] Team names/areas filled in the README
**Done when:** all 4 can clone, run `make check` green and open a test PR.

## M1 · Data and frozen splits
- [x] DRIAMS-A loaded (maldi-learn not used — numpy<2 requirement conflicts with shap/contourpy; pandas used instead, documented in pyproject.toml and BITACORA)
- [x] EDA: patients, replicates, years, prevalence per pair (notebooks/01_eda.ipynb + logbook)
- [x] Labelling rules fixed (R=1, S=0, I→1, discard -/NaN/mixed; implemented in labels.py). Note: INTRINSIC_RESISTANCE list is minimal — team must expand from EUCAST tables before final evaluation.
- [ ] Patient-level splits (CV) + temporal split + hospital split, stored in `data/splits/` — in progress on feat/m1-frozen-splits
- [ ] Test set frozen and documented; anti-leakage tests pass — in progress on feat/m1-frozen-splits
- [ ] Hospital split function (hospital_split) — will be added to splits.py in feat/m1-frozen-splits; no files generated (B/C/D not downloaded)
**Done when:** `pytest` shows zero patient overlap between train/val/test and the splits are in the repo.

## M2 · Evaluation pipeline and reproduced baseline
- [ ] Shared evaluation (AUROC, AUPRC, sens@spec, ECE, Brier, mean +- std)
- [ ] LR, LightGBM and MLP on binned spectra for the 3 pairs
- [ ] Comparison with Weis 2022; if not reproducible, a documented explanation
**Done when:** a `results/baseline/` table regenerates with a single command.

## M3 · Additional methods (>=2)
- [ ] Method A (e.g. 1D-CNN) with the same tuning effort as the baselines
- [ ] Method B (e.g. PIKE kernel on peaks / multi-task)
- [ ] Justification of the choice against the problem (not only a benchmark)
**Done when:** both methods run from YAML on the shared pipeline.

## M4 · RQ-c · Temporal and cross-hospital generalisation
- [ ] Train on early years -> test on the final year (all methods)
- [ ] Train on DRIAMS-A -> test on B/C/D
- [ ] What is lost and why; simple adaptation or fine-tuning
**Done when:** a degradation figure/table per method with uncertainty exists.

## M5 · RQ-d · Calibration and abstention
- [ ] Reliability diagrams, ECE, Brier; recalibration (temperature scaling / isotonic)
- [ ] Coverage-risk curve: patients treatable earlier at a fixed error rate
**Done when:** a coverage-error figure per method and pair exists.

## M6 · Interpretability (>=2 analyses)
- [ ] Global importance over m/z regions (SHAP/permutation); agreement across methods and folds
- [ ] m/z ~ 2415 peak in MRSA
- [ ] Stability under mass shifts + shortcut test (hospital/year)
- [ ] Sanity checks (random model / permuted labels)
**Done when:** every explanation is either validated or discarded with evidence.

## M7 · Optional
- [ ] RQ-a representation · [ ] RQ-b multi-task · [ ] RQ-e low data

## M8 · Delivery
- [ ] A0 poster (clinical question, data, methods, results, interpretability, limitations)
- [ ] `docs/REPRODUCE.md`: every figure/table -> config -> command
- [ ] Final README, clean repo, everyone can explain any part
**Done when:** a clean clone reproduces the poster figures.
