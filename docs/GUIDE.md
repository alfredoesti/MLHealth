# MLHealth repository guide

This is the single document every team member should read before contributing. It explains what is in the repository, how we work, and the rules we enforce. Everything in the repo is written in English.

---

## 1. What this project is

Project 1 of *Machine Learning for Healthcare* (UC3M 2026/27): predict antimicrobial resistance (AMR) from MALDI-TOF mass spectra using the open DRIAMS dataset.

- Clinical decision: after the species is identified, flag likely-resistant isolates so empirical therapy can be adjusted 24-72 h before the AST result.
- Core research questions: **RQ-c** (generalisation across time and hospitals) and **RQ-d** (calibration and selective prediction). Optional: RQ-a (representation), RQ-b (one model vs. multi-task), RQ-e (low data).
- Grading (course rubric): problem framing 20%, methodological depth 25%, experimental rigour 20%, interpretability and critical discussion 20%, poster/code/discussion 15%.
- Deliverables: an A0 portrait poster and this repo, which must reproduce every figure and table.

## 2. What is in the repository

| Path | Purpose |
|------|---------|
| `README.md` | Project overview, setup, layout, team table |
| `CONTRIBUTING.md` | Team workflow and project rules: branches, PRs, reviews, ownership |
| `docs/GUIDE.md` | This guide |
| `docs/BITACORA.md` | Logbook: one entry per work session, newest at the bottom |
| `docs/MILESTONES.md` | Milestones M0-M8 with "done when" criteria and a **Current state / Next step** block |
| `docs/REPRODUCE.md` | Figure/table -> config -> command |
| `src/amr_maldi/splits.py` | Patient-level K-fold, temporal split, leakage assertion. The only sanctioned way to split data |
| `src/amr_maldi/metrics.py` | AUROC, AUPRC, sensitivity at fixed specificity, ECE, Brier, and an `evaluate` bundle |
| `src/amr_maldi/models/` | One module per method, each with one maintainer |
| `scripts/` | Split generation, final evaluation and analysis scripts |
| `logs/` | Logs of the development and final runs (provenance) |
| `tests/` | pytest suite, including anti-leakage tests |
| `configs/` | One YAML per experiment |
| `data/` | Not versioned, except `data/README.md` and `data/splits/` |
| `results/` | Generated figures and tables, one subfolder per config |
| `notebooks/` | Exploration only; nothing important may depend on them |
| `.github/workflows/ci.yml` | CI: ruff, pytest, no-data check, logbook check |
| `.github/pull_request_template.md` | PR checklist |
| `Makefile`, `pyproject.toml`, `.pre-commit-config.yaml` | Tooling (`make check` = lint + tests) |

## 3. Session protocol

Every work session follows the same loop.

**Start**
1. Read `docs/MILESTONES.md` (Current state) and the last 3 entries of `docs/BITACORA.md`.
2. `git pull`, check you are on the right branch, run `make check`.
3. Agree on the task. Create a branch `type/short-description` (`feat/`, `fix/`, `exp/`, `docs/`). Never work on `main`.

**End**
1. `make check` is green.
2. Append a logbook entry using the template in `docs/BITACORA.md`.
3. Update `docs/MILESTONES.md`: tick finished items and rewrite **Current state** and **Exact next step** so a stranger could continue.

If you stop in the middle of something, say so explicitly in the logbook and in the milestones, with the exact file, branch and command where you left off.

## 4. Scientific rules

These protect the validity of the results and are checked in review.

1. **Split by patient/isolate, never by spectrum.** Technical replicates and repeated patients would otherwise leak. Use `amr_maldi.splits`.
2. **The test set is untouchable** until the final evaluation. Hyperparameters, normalisation, feature/peak selection and imputation use train/validation only.
3. **Splits are frozen.** They live in `data/splits/`; do not regenerate or edit without team agreement and a logbook entry.
4. **Labelling is fixed:** I is merged with R; intrinsically resistant species-drug combinations are excluded.
5. **Metrics:** AUPRC, sensitivity at fixed specificity, calibration (ECE, Brier, reliability diagrams), not only AUROC. Report mean +- std over several seeds/folds or bootstrap CIs.
6. **Fair comparisons:** same pipeline, same data reductions and same tuning effort for every method. A strong untuned-vs-tuned comparison is a known pitfall.
7. **Interpretability is a hypothesis.** Run sanity checks (random model, permuted labels), check stability, and confront results with domain knowledge (e.g. the m/z ~ 2415 PSM-mec peak for MRSA).
8. **Look for shortcuts:** can the hospital, year or sample type be predicted from the spectrum? If so, what does that imply for RQ-c?
9. **Reproducibility:** fixed seeds, logged configs, versioned splits, no raw data in git.
10. **Data ethics:** respect the DRIAMS licence, cite Weis et al. 2022, never try to re-identify anyone.

## 5. Code rules

- Reusable code in `src/amr_maldi/`; every new function has a test; every bug fix has a regression test.
- One idea per PR. No refactors mixed with features.
- `splits.py`, `metrics.py` and `data/splits/` are shared and frozen: change them only via a dedicated, announced PR.
- Each method lives in `src/amr_maldi/models/<name>.py` and has one maintainer; others do not rewrite it without talking to them.
- Every experiment is a YAML in `configs/` with a seed; outputs go to `results/<config>/`.
- Never disable or delete a test or linter to make CI pass.
- Never commit data, secrets, or files larger than 1 MB.
- Code, comments, docstrings, commit messages, PR text and plot labels are in English.

## 6. Guardrails that run automatically

| Layer | What it does |
|-------|--------------|
| `pre-commit` | Ruff lint/format, blocks files > 1 MB, fixes whitespace |
| `make check` | Ruff + pytest; must pass locally before any commit/PR |
| CI (GitHub Actions) | Ruff, pytest, fails if data is versioned, fails if `src/` changes without a `docs/BITACORA.md` change |
| Branch protection (set on GitHub) | PR required, 1 approval, green CI, no direct pushes to `main` |

## 7. Git conventions

- Branches: `feat/...`, `fix/...`, `exp/...`, `docs/...`.
- Commits: short, imperative English (`Add temporal split`).
- PRs: use the template; squash-merge by a reviewer who is not the author.
- Never force-push to shared branches.

## 8. Milestones at a glance

M0 scaffolding -> M1 data and frozen splits -> M2 evaluation pipeline and reproduced baseline -> M3 two or more extra methods -> M4 RQ-c -> M5 RQ-d -> M6 interpretability (>= 2 analyses) -> M7 optional RQs -> M8 poster and reproducibility. Details and "done when" criteria are in `docs/MILESTONES.md`.

## 9. Quick commands

```bash
pip install -e ".[dev]" && pre-commit install   # one-time setup
make check                                      # lint + tests
make fmt                                        # auto-fix lint and format
python -m amr_maldi.run --config configs/<experiment>.yaml   # run an experiment (see docs/REPRODUCE.md)
```
