# MLHealth: AMR prediction from MALDI-TOF mass spectra (DRIAMS)

Project 1 of *Machine Learning for Healthcare* (UC3M, 2026/27, Prof. Pablo M. Olmos).
Team of 3. Deliverables: an A0 poster and this repository (it must reproduce every figure and table).

## 1. Clinical question

> After MALDI-TOF identifies the species, flag isolates likely to be resistant to an antibiotic so that empirical therapy can be adjusted 24-72 h before the antimicrobial susceptibility test (AST) is available.

This sentence fixes the prediction target (resistant vs. not resistant), what is known at prediction time (only the spectrum and the species) and the metrics (AUPRC, sensitivity at fixed specificity, calibration).

## 2. Data

- **DRIAMS** (Weis et al., Nat. Med. 2022): MALDI-TOF spectra paired with S/I/R phenotypes from four Swiss laboratories. DRIAMS-A (Basel, 2015-2018, ~145,000 spectra) for development; B, C, D for external validation.
- Download: Dryad, doi:10.5061/dryad.bzkh1899q. Set `MLSALUD_DATA_DIR` to your download path (e.g. `D:\DRIAMS`). **Data is never committed** (licence and size). See `data/README.md`.
- Pairs: *S. aureus*-oxacillin (MRSA), *E. coli*-ceftriaxone, *K. pneumoniae*-ceftriaxone.
- Fixed conventions: I is merged with R; intrinsically resistant species-drug combinations are excluded; splits are by patient/isolate code (technical replicates exist).

## 3. Research questions

| ID | Question | Summary |
|----|----------|---------|
| **RQ-c** | Generalisation across time and hospitals | Train on DRIAMS-A 2015-2017, test on DRIAMS-A 2018; train on A, test on B/C/D. How much performance is lost, and does adding a few labelled local cases recover it? |
| **RQ-d** | Trustworthy, selective prediction | Calibration (ECE, Brier, reliability diagrams) and abstention: how many patients could get an early answer at a fixed error rate? |

## 4. Methods

1. **Baseline models from Weis 2022**: logistic regression, LightGBM and MLP on binned spectra (6000 bins).
2. **Two additional methods**: **PIKE-GP** (Gaussian process with the PIKE kernel, which smooths peaks before comparing spectra, robust to small mass shifts) and a **1D-CNN** (learns local peak shapes).
3. **Same tuning budget for every model**: 8 hyperparameter configurations each, chosen on the training data only (DRIAMS-A 2015-2017); same pipeline, data reductions and metrics for all.
4. **Ablation, tuned vs default hyperparameters**: only logistic regression benefits (AUROC +0.02 to +0.04, AUPRC +0.05 to +0.09, calibration error halved); LightGBM and the MLP change by at most 0.01 in AUROC and AUPRC.

In CV, PIKE-GP ranks first for MRSA and *K. pneumoniae* and LightGBM for *E. coli* (AUROC 0.77-0.90 for these two models); the 1D-CNN ranks last for all three pairs (likely too little data: 2,300-3,900 training spectra per pair).

### 4.1 Comparison with Weis 2022

Our CV numbers are higher than those published by Weis et al. (2022). The most likely reason is that our splits keep the DRIAMS-A `HospitalHygiene` screening swabs, which the original study excludes: they are 8-13 % of the training spectra, 97-98 % resistant, and about half of all resistant labels. Removing them brings LightGBM to about the published level for MRSA and *E. coli* (AUROC 0.78 and 0.72 vs 0.80 and 0.74) and below it for *K. pneumoniae* (0.61 vs 0.67, not yet explained). Scoring with the published protocol (10 random 80/20 splits) does not change our numbers. Details: `results/weis_comparison/differences.md` and `docs/MILESTONES.md`.

## 5. Interpretability

What we did (`python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml`, regions in `results/m6_interpret_mac/`):

- **Two methods**: SHAP on LightGBM and the weights of an L1 logistic regression, each giving the top-50 m/z regions per pair.
- **Is it signal or noise?** On different data splits each method keeps 52-73 % of its top-50 regions; the two methods share 38-48 %. **Permuted-label control**: with shuffled labels the overlap drops to 4-7 %.
- **Known biology**: the MRSA peak at m/z ~2415 (PSM-mec) is used, but it is not a main region (rank 63 to 398 of 6000).
- **Shortcuts**: 17-47 % of the main regions mainly recognise screening swabs rather than resistance among clinical samples. The spectrum predicts the **hospital** almost perfectly (AUROC 0.99-1.00), which may explain the drop on B/C/D; the **year** is also detectable, but the models do not use it.

Not done (planned in the proposal): the **deletion test** (remove the top regions and measure the loss) and the **sample-type shortcut test**.

## 6. Main results

All numbers in this section (and on the poster) include the `HospitalHygiene` screening swabs (Section 4.1), so they are **probably optimistic** for patients with an infection.

- **RQ-c (generalisation).** One year later in the same hospital the models hold up: LightGBM AUROC on DRIAMS-A 2018 is 0.83 (MRSA), 0.86 (*E. coli*) and 0.76 (*K. pneumoniae*), close to CV. In other hospitals (B/C/D) performance drops for every model, most for *K. pneumoniae* (near chance at C). Adding up to 200 labelled local cases helps at B and C, hardly at D, and never reaches the level of hospital A.
- **RQ-d (trust and abstention).** Raw probabilities are miscalibrated; temperature scaling fixes this at hospital A (ECE on 2017 data from 0.11 to about 0.05). With error limits fixed before the test (strict 2 % / 10 %), only 8 % of isolates at A 2018 and 4 % elsewhere get an early answer, and the limits do not transfer: the limit on wrong "resistant" calls held in 11 of 18 cases at A but only 3 of 95 at other hospitals.

## 7. Repository layout

```
├── CONTRIBUTING.md          # team workflow and project rules
├── configs/                 # experiment YAMLs (every experiment = one config)
├── data/                    # NOT versioned (only README and splits)
│   └── splits/              # versioned splits (patient ids per fold)
├── docs/
│   ├── GUIDE.md             # full repo guide and working rules
│   ├── BITACORA.md          # per-session logbook
│   ├── MILESTONES.md        # milestones and next step
│   └── REPRODUCE.md         # every table/figure -> config -> command
├── notebooks/               # exploration (never the source of truth)
├── src/amr_maldi/           # reusable code
│   ├── splits.py            # patient / time / hospital splits
│   └── metrics.py           # AUROC, AUPRC, sens@spec, ECE, Brier
├── tests/                   # pytest (includes anti-leakage tests)
├── scripts/                 # one-off and final-evaluation scripts
├── results/                 # generated figures and tables (per config)
├── logs/                    # logs of the final and development runs (provenance)
└── .github/                 # CI and PR template
```

## 8. Setup

Python >= 3.10. DRIAMS must be downloaded separately (see Section 2 and `data/README.md`).

```bash
git clone https://github.com/alfredoesti/MLHealth.git && cd MLHealth
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
export MLSALUD_DATA_DIR=/path/to/DRIAMS   # folder that contains DRIAMS-A ... DRIAMS-D
export OMP_NUM_THREADS=1                  # Windows PowerShell: $env:MLSALUD_DATA_DIR = "D:\DRIAMS"; $env:OMP_NUM_THREADS = "1"
make check                                # lint + tests (equivalent: ruff check . && ruff format --check . && pytest -q)
```

## 9. Reproducing every figure and table

Every result in `results/` is produced by one command from a YAML in `configs/` (seed 42), run from the repository root. The complete mapping (output file -> command -> approximate run time) is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In order:

1. **Frozen splits** (already committed in `data/splits/`; only needed to check them): `python scripts/generate_splits.py` and `python scripts/generate_external_splits.py`.
2. **Development experiments** (no test data): baselines `python -m amr_maldi.run --config configs/baseline_tuned.yaml`, additional methods `configs/m3_tuned.yaml`, temporal generalisation `python -m amr_maldi.generalisation --config configs/m4_temporal_dev.yaml`, calibration and abstention `python -m amr_maldi.trust --config configs/m5_trust.yaml`, adaptation `python -m amr_maldi.adaptation --config configs/m4_adaptation_temporal.yaml --mode temporal`, interpretability `python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml`, plus the comparison with Weis 2022 and the ablations listed in `docs/REPRODUCE.md`.
3. **Final evaluation** on the frozen test sets (2018 and DRIAMS-B/C/D), run once: `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode {temporal,external} --confirm-final-evaluation ...` (full commands in `docs/REPRODUCE.md`, Section 3).
4. **Poster figures** (no data needed, seconds): `python scripts/make_poster_figures.py --out results/poster` draws every figure of the A0 poster from the committed CSVs (mapping per panel in `docs/REPRODUCE.md`, Section 4).

Per-spectrum predictions and files larger than 1 MB are not committed; the commands above recreate them.

## 10. How we work

Short version (details in `docs/GUIDE.md` and `CONTRIBUTING.md`): one branch per task, small PRs, green `make check`, review by another person, one logbook entry per session, milestones kept up to date. `main` is protected. **Everything in this repo (code, comments, docs, commits, PRs, logbook) is written in English.**

## 11. Team

Alfredo Estirado Cubero, Javier Molina Infante, Jacobo Taboada Esteban.

## 12. References

- Weis et al., *Nature Medicine* 28:164-174, 2022 (DRIAMS, baseline).
- Weis et al., *Bioinformatics (ISMB)*, 2020 (PIKE).
- Guerrero-Lopez et al., *Eng. Appl. Artif. Intell.*, 2023.
- Visona et al., *Bioinformatics*, 2023.
- Guo et al., *On calibration of modern neural networks*, ICML 2017.
- Adebayo et al., *Sanity checks for saliency maps*, NeurIPS 2018.
