# MLHealth: AMR prediction from MALDI-TOF mass spectra (DRIAMS)

Project 1 of *Machine Learning for Healthcare* (UC3M, 2026/27, Prof. Pablo M. Olmos).
Team of 3. Deliverables: an A0 poster and this repository (it must reproduce every figure and table).

## 1. Clinical question

> After MALDI-TOF identifies the species, flag isolates likely to be resistant to an antibiotic so that empirical therapy can be adjusted 24-72 h before the antimicrobial susceptibility test (AST) is available.

This sentence fixes the prediction target (resistant vs. not resistant), what is known at prediction time (only the spectrum and the species) and the metrics (AUPRC, sensitivity at fixed specificity, calibration).

## 2. Data

- **DRIAMS** (Weis et al., Nat. Med. 2022): MALDI-TOF spectra paired with S/I/R phenotypes from four Swiss laboratories. DRIAMS-A (Basel, 2015-2018, ~145,000 spectra) for development; B, C, D for external validation.
- Download: Dryad, doi:10.5061/dryad.bzkh1899q. Set `MLSALUD_DATA_DIR` to your download path (e.g. `D:\DRIAMS`). **Data is never committed** (licence and size). See `data/README.md`.
- Initial pairs: *S. aureus*-oxacillin (MRSA), *E. coli*-ceftriaxone, *K. pneumoniae*-ceftriaxone.
- Fixed conventions: I is merged with R; intrinsically resistant species-drug combinations are excluded; splits are by patient/isolate code (technical replicates exist).

## 3. Research questions

Core (mandatory for the team):

| ID | Question | Summary |
|----|----------|---------|
| **RQ-c** | Generalisation across time and hospitals | Train on early years of DRIAMS-A, test on the last year; train on A, test on B/C/D. How much performance is lost, and do simple domain adaptation or fine-tuning recover it? |
| **RQ-d** | Trustworthy, selective prediction | Calibration (ECE, Brier, reliability diagrams) and abstention: how many patients could be treated earlier at a fixed error rate? |

Optional (if time allows): **RQ-a** representation (binned vs. peaks vs. learned), **RQ-b** one model per pair vs. multi-task, **RQ-e** learning curves in low-data regimes.

## 4. Methods

1. **Baseline in the style of Weis 2022**: logistic regression, LightGBM and MLP on binned spectra (same model families; our CV numbers are higher than theirs and the gap is not fully explained, see `docs/MILESTONES.md`, M2).
2. At least two further methods, justified against the problem (e.g. 1D-CNN, PIKE kernel on peaks, multi-species/drug model).
3. Same evaluation pipeline, same data reductions and same tuning effort for every method.

## 5. Interpretability (at least two analyses)

- Global importance (SHAP / permutation / L1 models) over m/z regions: do methods and folds agree? Does the m/z ~ 2415 peak (PSM-mec) show up for MRSA?
- Stability of explanations under small mass shifts, and a shortcut test (can hospital / year / sample type be predicted from the spectrum?).
- Sanity checks (random model / permuted labels) before interpreting any attribution map.

## 6. Repository layout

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

## 7. Setup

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

## 8. Reproducing every figure and table

Every result in `results/` is produced by one command from a YAML in `configs/` (seed 42), run from the repository root. The complete mapping (output file -> command -> approximate run time) is in [`docs/REPRODUCE.md`](docs/REPRODUCE.md). In order:

1. **Frozen splits** (already committed in `data/splits/`; only needed to check them): `python scripts/generate_splits.py` and `python scripts/generate_external_splits.py`.
2. **Development experiments** (no test data): baselines `python -m amr_maldi.run --config configs/baseline_tuned.yaml`, additional methods `configs/m3_tuned.yaml`, temporal generalisation `python -m amr_maldi.generalisation --config configs/m4_temporal_dev.yaml`, calibration and abstention `python -m amr_maldi.trust --config configs/m5_trust.yaml`, adaptation `python -m amr_maldi.adaptation --config configs/m4_adaptation_temporal.yaml --mode temporal`, interpretability `python -m amr_maldi.interpret_run --config configs/m6_interpret.yaml`, plus the comparison with Weis 2022 and the ablations listed in `docs/REPRODUCE.md`.
3. **Final evaluation** on the frozen test sets (2018 and DRIAMS-B/C/D), run once: `python scripts/final_evaluation.py --config configs/m4_final.yaml --mode {temporal,external} --confirm-final-evaluation ...` (full commands in `docs/REPRODUCE.md`, Section 3).

Per-spectrum predictions and files larger than 1 MB are not committed; the commands above recreate them.

## 9. How we work

Short version (details in `docs/GUIDE.md` and `CONTRIBUTING.md`): one branch per task, small PRs, green `make check`, review by another person, one logbook entry per session, milestones kept up to date. `main` is protected. **Everything in this repo (code, comments, docs, commits, PRs, logbook) is written in English.**

## 10. Team

Javier, Alfredo and Jacobo.

## 11. References

- Weis et al., *Nature Medicine* 28:164-174, 2022 (DRIAMS, baseline).
- Weis et al., *Bioinformatics (ISMB)*, 2020 (PIKE).
- Guerrero-Lopez et al., *Eng. Appl. Artif. Intell.*, 2023.
- Visona et al., *Bioinformatics*, 2023.
- Guo et al., *On calibration of modern neural networks*, ICML 2017.
- Adebayo et al., *Sanity checks for saliency maps*, NeurIPS 2018.
