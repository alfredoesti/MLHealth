# Reproducing every table and figure

Every result in `results/` is produced by one command from a YAML in `configs/` (seed 42).
Commands are run from the repository root with the project virtual environment.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export MLSALUD_DATA_DIR=/path/to/DRIAMS               # folder that contains DRIAMS-A ... DRIAMS-D
export OMP_NUM_THREADS=1
make check                                            # ruff check . ; ruff format --check . ; pytest -q
```

On Windows PowerShell use `$env:MLSALUD_DATA_DIR = "D:\DRIAMS"` and `$env:OMP_NUM_THREADS = "1"`.

DRIAMS is never in the repository (Dryad doi:10.5061/dryad.bzkh1899q). Spectra are cached in
`data/processed/spectra_cache` (ignored by git) on first use.
Approximate times are for one 16-thread laptop.

## 1. Frozen splits (M1)

| Output | Command | Notes |
|---|---|---|
| `data/splits/{pair}/` (holdout, CV folds, temporal) | `python scripts/generate_splits.py` | Frozen; regenerating needs team agreement. Group = numeric patient base (logbook Session 16). |
| `data/splits/{pair}/external/` (B/C/D test sets) | `python scripts/generate_external_splits.py` | Frozen; refuses to overwrite. `--add-proxy` only adds proxy-label cells (Session 21). |

## 2. Development experiments (no test data)

| Output | Command | Time |
|---|---|---|
| `results/baseline_tuned/cv_summary.csv`, `cv_per_fold.csv` (M2: LR, LightGBM, MLP) | `python -m amr_maldi.run --config configs/baseline_tuned.yaml` | ~2 h 10 |
| `results/m2_ablation_untuned/`, `results/m2_ablation_tuned/` (Task 1: untuned vs tuned LR/LightGBM/MLP, same folds, same machine) | `python -m amr_maldi.run --config configs/m2_ablation_untuned.yaml` and `python -m amr_maldi.run --config configs/m2_ablation_tuned.yaml` | ~5 min and ~1 h 15 (Mac M5 Pro, in parallel with other runs) |
| `results/m2_ablation/untuned_vs_tuned_{per_fold,summary}.csv` (paired fold-by-fold differences) | `python scripts/ablation_compare.py --a results/m2_ablation_untuned/cv_per_fold.csv --b results/m2_ablation_tuned/cv_per_fold.csv --label untuned_vs_tuned --out results/m2_ablation` | seconds |
| `results/m2_ablation/windows_vs_mac_tuned_{per_fold,summary}.csv` (same config, Windows vs Mac) | `python scripts/ablation_compare.py --a results/baseline_tuned/cv_per_fold.csv --b results/m2_ablation_tuned/cv_per_fold.csv --label windows_vs_mac_tuned --out results/m2_ablation` | seconds |
| `results/m3_tuned/cv_summary.csv`, `cv_per_fold.csv` (M3: PIKE-GP, 1D-CNN) | `python -m amr_maldi.run --config configs/m3_tuned.yaml` | ~3 h 15 |
| `results/weis_comparison/weis_comparison.{csv,md}` (M2 vs Weis 2022) | `python scripts/weis_comparison.py --summary results/baseline_tuned/cv_summary.csv results/m3_tuned/cv_summary.csv --out results/weis_comparison` | seconds |
| `results/m4_temporal_dev/temporal_dev.csv` (M4: 2015-2016 -> 2017) | `python -m amr_maldi.generalisation --config configs/m4_temporal_dev.yaml` | ~15 min |
| `results/m5_trust/*.csv` and `figures/` (M5: calibration, recalibration, abstention) | `python -m amr_maldi.trust --config configs/m5_trust.yaml` | ~10 min |
| fixed per-pair hyper-parameters in `configs/m4_adaptation_temporal.yaml` | `python scripts/select_fixed_params.py --temporal results/m4_temporal_dev/temporal_dev.csv --tuning-config configs/m4_temporal_dev.yaml --config configs/m4_adaptation_temporal.yaml` | seconds |
| fixed per-pair hyper-parameters in `configs/m4_adaptation_hospital.yaml`, `configs/m6_interpret.yaml` | `python scripts/select_fixed_params.py --cv results/baseline_tuned/cv_per_fold.csv results/m3_tuned/cv_per_fold.csv --tuning-config configs/baseline_tuned.yaml configs/m3_tuned.yaml --config configs/m4_adaptation_hospital.yaml configs/m6_interpret.yaml` | seconds |
| `results/m4_adaptation_temporal/adaptation_summary.csv` and `figures/` (M4 adaptation in time) | `python -m amr_maldi.adaptation --config configs/m4_adaptation_temporal.yaml --mode temporal` | ~1 h 40 |
| `results/m6_interpret/*.csv` and `figures/` (M6) | `python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml` | ~1 h 30 |
| `results/m6_interpret_mac/*.csv`, `importance.csv` (not committed, 6.8 MB) and `figures/importance_*.png` (Task 4: M6 rerun on the Mac without PIKE-GP) | `python -m amr_maldi.interpret_run --config configs/m6_interpret_mac.yaml` | ~2 h 35 (Mac, in parallel with other runs) |
| `results/m6_interpret_mac/main_regions.csv` and `figures/importance_regions_*.png` (Task 4: main m/z regions, HospitalHygiene check) | `python scripts/mark_importance_regions.py --importance results/m6_interpret_mac/importance.csv --out results/m6_interpret_mac --workstation-check` | ~1 min |
| `results/temporal_shortcut/*.csv` (year shortcut and prevalence-matched AUPRC) | `python scripts/temporal_shortcut_check.py --out results/temporal_shortcut` | seconds |
| `results/m5_trust/final_thresholds_{external,temporal}.csv` (abstention thresholds for the final run) | `python scripts/abstention_thresholds.py --config configs/m5_trust.yaml` | seconds |
| `results/weis_protocol/*.csv` (Task 6a: Weis 2022 protocol inside holdout_train, all spectra; predictions not committed) | `python -m amr_maldi.weis_protocol --config configs/weis_protocol.yaml` | ~2 h 40 (Mac, 12 jobs) |
| `results/weis_protocol_no_hygiene/*.csv` (Task 6b: same, HospitalHygiene spectra excluded as in the authors' code) | `python -m amr_maldi.weis_protocol --config configs/weis_protocol_no_hygiene.yaml` | ~1 h 35 (Mac, 12 jobs) |
| `results/weis_comparison/hygiene_subset_{per_fold,summary}.csv` (Task 2: CV predictions scored with and without HospitalHygiene spectra) | first run `configs/m2_ablation_untuned.yaml` and `configs/m2_ablation_tuned.yaml` (they write the uncommitted `cv_predictions.csv`), then `python scripts/hygiene_subset_check.py --predictions results/m2_ablation_untuned/cv_predictions.csv results/m2_ablation_tuned/cv_predictions.csv --out results/weis_comparison` | ~1 min (after the runs) |

## 3. Final evaluation (frozen test sets, run once)

Only with the team's go-ahead; the pre-registration is in `docs/BITACORA.md`.

| Output | Command |
|---|---|
| `results/m4_final/final_temporal.csv`, `final_temporal_abstention.csv` (2018) | `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode temporal --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_temporal.csv` |
| `results/m4_final/final_external.csv`, `final_external_abstention.csv` (B, C, D) | `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode external --confirm-final-evaluation --abstention-thresholds results/m5_trust/final_thresholds_external.csv` |
| `results/m4_adaptation_hospital/adaptation_summary.csv`, `adaptation_metrics.csv` (M4 adaptation A -> B/C/D) | `python -m amr_maldi.adaptation --config configs/m4_adaptation_hospital.yaml --mode hospital --confirm-final-evaluation` |
| `results/m6_interpret/site_shortcut.csv` (can spectra predict the hospital?) | `python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml --site-shortcut --confirm-final-evaluation` |
| `results/m4_final/prevalence_matched.csv` (pre-registered dev vs final AUPRC at matched prevalence) | `python scripts/prevalence_matched_final.py --out results/m4_final` (needs the predictions of the four runs above and of the development runs) |

`site_shortcut.csv` comes from the final run at `e8cc52b` (it writes no run_info; provenance in `logs/final_eval_2026-12-07/`), while the other files in `results/m6_interpret/` come from the development rerun at `8241674`. The hospital adaptation and site-shortcut runs were authorised by the team only inside this single final evaluation
(logbook Session 23). The exact runner used is `logs/final_eval_2026-12-07/run.ps1`.

Note on `results/m4_adaptation_hospital/`: `n_target_labelled` is the nominal size; the labelled
set is `pool[:k]`, so in sites whose adaptation pool (about half of the site's spectra) is smaller
than k, fewer spectra are labelled (at 200: ~106 E. coli@B, ~76 K. pneumoniae@B, ~172 S. aureus@B,
~184 K. pneumoniae@C; logbook Session 28).

## 4. Poster figures (no DRIAMS data, seconds)

Every figure of the A0 poster is drawn from the committed CSVs above (and `configs/weis2022_reference.yaml`) by one script:

```bash
python scripts/make_poster_figures.py --out results/poster
```

| Poster panel | File in `results/poster/` | Source |
|---|---|---|
| 1. The problem | `fig_p1_clinical_pipeline.pdf` | diagram (no data) |
| 2. The data (tables) | (numbers in the poster text) | spectra and resistant counts per pair: `python scripts/label_counts.py` (needs DRIAMS); spectra per external site: rows of `data/splits/*/external/*_test.csv` |
| 3. How we split, measure and test | `fig_p3_test_design.pdf` | diagram (no data) |
| 5. Screening swabs | `fig_p5_screening.pdf` | `results/weis_protocol/summary.csv`, `results/weis_protocol_no_hygiene/summary.csv`, `configs/weis2022_reference.yaml` (LightGBM) |
| 6. RQ (c), hospitals | `fig_p6_hospitals.pdf` | `results/baseline_tuned/cv_summary.csv` (practice, mean +- sd), `results/m4_final/final_temporal.csv`, `final_external.csv` (LightGBM, bootstrap 95% CI; open markers = `low_power`) |
| 6. RQ (c), local cases | `fig_p6_local_cases.pdf` | `results/m4_adaptation_hospital/adaptation_summary.csv` (mean of the five models, `source_only` vs `pooled` at the largest size); dashed line = mean CV AUROC of the five models (`baseline_tuned` + `m3_tuned`) |
| 7. RQ (d), early answers | `fig_p7_early_answers.pdf` | `results/m4_final/final_{temporal,external}_abstention.csv` (median coverage over pairs, models and sites) |
| 8. Interpretability, biology or shortcut | `fig_p8_regions.pdf` | `results/m6_interpret_mac/main_regions.csv` (share of each analysis's main regions by `region_reading`) |
| 8. Interpretability, validation | `fig_p8_validation.pdf` | `results/m6_interpret_mac/stability.csv` (top-50 overlap: bar = mean over pairs, whisker = range) |

The other numbers quoted on the poster come from the same CSVs and from the ablation (`results/m2_ablation/`), calibration (`results/m5_trust/`), interpretability (`results/m6_interpret*/`) and shortcut (`results/temporal_shortcut/`, `results/m6_interpret/site_shortcut.csv`) outputs listed above.

## Files that are not versioned

Per-spectrum predictions (`*_predictions.csv`), figures (except the M5 calibration and
risk-coverage figures in `results/m5_trust/figures/`, committed for the poster) and files
larger than 1 MB are not committed (spectrum codes with labels are derived data). Re-running the commands above
recreates them.
