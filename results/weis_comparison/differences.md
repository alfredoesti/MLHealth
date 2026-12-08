# Differences between our evaluation and Weis et al. 2022 (Task 2)

Sources: authors' public code (github.com/BorgwardtLab/maldi_amr, `amr_maldi_ml/models.py`,
`utilities.py`, `curves_per_species_and_antibiotic.py`, read 2026-12-08; branch `master`),
the published abstract (PubMed PMID 35013613, doi:10.1038/s41591-021-01619-9) and our
configs. The full text and Fig. 2 of the article were not accessible (not open access, not in
PMC): rows marked *not verified* could not be checked.

## Setup

| Aspect | Weis et al. 2022 | Ours (M2, `configs/baseline_tuned.yaml`) | Effect tested? |
|---|---|---|---|
| Site, years | DRIAMS-A, all years (`'*'`) | DRIAMS-A 2015-2018 | - |
| **Sample filter** | **excludes workstation `HospitalHygiene`** (screening samples) | **none**: 312 / 516 / 177 HospitalHygiene spectra in holdout_train (10.4% / 13.1% / 7.6%), **97-98% resistant, 48-58% of all resistant labels** | **yes** (below) |
| Resistant prevalence in development data | not verified (lower if HospitalHygiene is excluded) | 19.0% / 21.8% / 15.7%; without HospitalHygiene 9.9% / 10.5% / 8.9% | via the filter |
| Label rules | not verified | R=1, S=0, I->1; mixed / missing discarded | no |
| Features | DRIAMS 6000-bin binned spectra (not verified in the code read) | DRIAMS `binned_6000` files | no |
| Outer evaluation | 80/20 train/test split, stratified by case number and label (`maldi_learn.case_based_stratification`; test size not in the code read), repeated over seeds (10 per our reference config, from the preprint) | 5-fold StratifiedGroupKFold by patient inside holdout_train (one seed) | yes (Task 6a: no effect) |
| Model selection | `GridSearchCV`, 5-fold (not grouped), scored by **AUROC** | one grouped inner split (~20%), 8 random configurations, scored by **AUPRC** | yes (Task 6a) |
| Class weights | `class_weight="balanced"` (LR, LightGBM) | none | yes (Task 6a) |
| LR | saga, l1 / l2 / none, C 10^-3..10^3, scaler searched (none / StandardScaler) | lbfgs, l2, C log-uniform 10^-4..10, StandardScaler | yes (Task 6a; grid kept, solver changed) |
| LightGBM | grid over boosting type (gbdt, dart, goss, rf), n_estimators 25-200, learning rate 10^-3..10^3 | random search over n_estimators 100-600, learning rate, num_leaves, min_child_samples, colsample_bytree | partly (Task 6a, reduced grid) |
| MLP | not read | sklearn MLP, random search | no (not in Task 6) |
| Calibration | "calibrated classifiers" (abstract) | none in M2 | no |

## Numbers (AUROC / AUPRC, mean over folds or splits)

Mean ± std over the 5 CV folds (1, 2) or the 10 outer splits (3, 4); Weis 2022 as in
`configs/weis2022_reference.yaml` (Fig. 2 of the preprint, partially verified). Development data only
(holdout_train: DRIAMS-A 2015-2018, patient-level random holdout); holdout_test, temporal_test and B/C/D
not read. Column (2) does not retrain: it scores the
out-of-fold predictions of (1) on the clinical (non-HospitalHygiene) spectra only
(`results/weis_comparison/hygiene_subset_summary.csv`). Columns (3) and (4) are Task 6
(`results/weis_protocol/`, `results/weis_protocol_no_hygiene/`, PR #22, pending merge;
LR and LightGBM only, reduced LightGBM grid). Columns (1)-(2) come from the Task 1 runs (PR #20,
pending merge; one CV seed); (3)-(4) from 10 outer splits. ECE and Brier are in the source CSVs
(not tabulated): for LR, balanced class weights in (3)-(4) give poor calibration (ECE 0.11-0.36 vs 0.05-0.08 in
(1)); LightGBM ECE is similar (0.08-0.10) (Session 31). Resistant prevalence: (1) 19.0 / 21.8 / 15.7 %,
(2) 9.9 / 10.5 / 8.9 %, (3) 19.1 / 20.8 / 15.7 %, (4) 9.2 / 10.1 / 9.6 % (S. aureus / E. coli /
K. pneumoniae).

| Pair | Model | (1) Ours, M2 CV, all spectra | (2) Same predictions, scored without HospitalHygiene | (3) Weis protocol, all spectra (Task 6a) | (4) Weis protocol, retrained without HospitalHygiene (Task 6b) | Weis 2022 |
|---|---|---|---|---|---|---|
| S. aureus / oxacillin | LightGBM | 0.885 ± 0.045 / 0.796 ± 0.072 | 0.780 ± 0.064 / 0.412 ± 0.135 | 0.881 ± 0.032 / 0.783 ± 0.047 | 0.777 ± 0.036 / 0.400 ± 0.045 | 0.80 ± 0.03 / 0.49 ± 0.06 |
| S. aureus / oxacillin | LR | 0.865 ± 0.037 / 0.739 ± 0.050 | 0.751 ± 0.055 / 0.337 ± 0.063 | 0.886 ± 0.032 / 0.753 ± 0.055 | 0.793 ± 0.049 / 0.415 ± 0.089 | 0.75 ± 0.04 / 0.37 ± 0.07 |
| S. aureus / oxacillin | MLP | 0.855 ± 0.026 / 0.717 ± 0.045 | 0.741 ± 0.028 / 0.320 ± 0.074 | - | - | 0.79 ± 0.03 / 0.46 ± 0.10 |
| E. coli / ceftriaxone | LightGBM | 0.869 ± 0.022 / 0.753 ± 0.025 | 0.750 ± 0.049 / 0.299 ± 0.075 | 0.857 ± 0.024 / 0.739 ± 0.045 | 0.723 ± 0.053 / 0.284 ± 0.084 | 0.74 ± 0.02 / 0.30 ± 0.03 |
| E. coli / ceftriaxone | LR | 0.816 ± 0.038 / 0.645 ± 0.051 | 0.680 ± 0.047 / 0.216 ± 0.070 | 0.828 ± 0.016 / 0.676 ± 0.044 | 0.722 ± 0.066 / 0.270 ± 0.081 | 0.70 ± 0.03 / 0.24 ± 0.02 |
| E. coli / ceftriaxone | MLP | 0.805 ± 0.032 / 0.635 ± 0.035 | 0.659 ± 0.058 / 0.217 ± 0.060 | - | - | 0.68 ± 0.03 / 0.22 ± 0.03 |
| K. pneumoniae / ceftriaxone | LightGBM | 0.772 ± 0.038 / 0.598 ± 0.073 | 0.637 ± 0.030 / 0.213 ± 0.051 | 0.777 ± 0.030 / 0.598 ± 0.053 | 0.615 ± 0.058 / 0.180 ± 0.047 | 0.67 ± 0.03 / 0.24 ± 0.05 |
| K. pneumoniae / ceftriaxone | LR | 0.785 ± 0.034 / 0.566 ± 0.032 | 0.660 ± 0.060 / 0.209 ± 0.116 | 0.797 ± 0.052 / 0.610 ± 0.093 | 0.613 ± 0.056 / 0.177 ± 0.055 | 0.68 ± 0.04 / 0.26 ± 0.07 |
| K. pneumoniae / ceftriaxone | MLP | 0.748 ± 0.031 / 0.504 ± 0.032 | 0.631 ± 0.069 / 0.194 ± 0.089 | - | - | 0.74 ± 0.04 / 0.33 ± 0.07 |

Reading:
- (3) ≈ (1): the authors' protocol (repeated 80/20 splits, AUROC grid search, balanced class
  weights, their LR grid) gives the same numbers as our CV. The protocol is not the explanation.
- (2) and (4) drop to the published level: AUROC falls by 0.09-0.18 and AUPRC by 0.31-0.46.
  (2) and (4) agree within 0.05 AUROC / 0.08 AUPRC (different models), so retraining without screening spectra changes
  little; what matters is that the screening spectra are easy positives in the evaluation.
- Remaining gaps after (4): S. aureus and E. coli within ~0.05 AUROC / 0.09 AUPRC of Weis 2022
  (above and below); K. pneumoniae 0.06-0.07 AUROC and 0.06-0.08 AUPRC below (not explained: our
  development set is 80% of DRIAMS-A 2015-2018, label rules may differ; not verified). Our MLP stays below theirs (not
  re-run with their protocol).

## Conclusion

**Provisional:** our development numbers are higher than Weis 2022 mainly because our DRIAMS-A
data keep the `HospitalHygiene` screening spectra (8-13% of holdout_train, 97-98% resistant,
48-58% of all resistant labels), which the authors' code excludes. With their protocol on all
spectra we reproduce our own numbers; without those spectra we land at the published level for
S. aureus and E. coli and somewhat below it for K. pneumoniae. It stays provisional because the
article's full text could not be read (Fig. 2 values come from the preprint), the label rules
may differ, our development set is an 80% patient holdout of DRIAMS-A 2015-2018 (theirs: the whole
filtered DRIAMS-A), and the LightGBM grid was reduced. **Consequence:** every earlier headline
number of the project (M2-M5 and the final 2018 / B/C/D evaluation) includes screening spectra
and is likely optimistic for clinical isolates; this is stated as a limitation, and no test set
is re-evaluated.
