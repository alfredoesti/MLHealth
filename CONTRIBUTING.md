# How we work

All text in this repo (code, comments, docs, commits, PRs, logbook) is in English.

## Flow
1. Pick or create an issue (one concrete task, with an owner).
2. Branch from `main`: `feat/...`, `fix/...`, `exp/...`, `docs/...`.
3. Work in small commits (imperative English messages: `Add stratified patient split`).
4. `make check` green (lint + tests). `pre-commit` covers part of it automatically.
5. Open a PR using the template. Another person reviews and merges it (squash). Nobody merges their own PR.
6. Close the session by updating `docs/BITACORA.md` and `docs/MILESTONES.md`.

## Protected `main` (configure on GitHub after the repo exists)
- Requires a PR, 1 approval and green CI.
- No direct pushes, no force-pushes.

## Module ownership
- `splits.py`, `metrics.py` and `data/splits/` are **shared and frozen**: change them only through a dedicated PR announced to the team.
- Each method lives in its own module (`src/amr_maldi/models/<name>.py`) maintained by one person; others may use it but should not rewrite it without talking first.

## Experiments
- One experiment = one YAML in `configs/` + outputs in `results/<config>/`.
- Always several seeds; record the seed and the split version.
- Never tune anything on the test set.

## Logbook and milestones
- One entry per work session (even a short one), written at the end of the session.
- `docs/MILESTONES.md` always reflects the real state: if you leave something half-done, write exactly where to continue.

## Scientific rules (non-negotiable)
- **The split is the experiment.** Always split by patient/isolate code, never by spectrum. Use only `amr_maldi.splits`.
- **The test set is untouchable.** No evaluating, tuning or looking at test metrics during development. Hyperparameters, normalisation, bin/peak selection and imputation are fitted on train/validation only. The frozen test CSVs (`data/splits/*/holdout_test.csv`, `data/splits/*/temporal_test.csv`) are committed for reproducibility. They may be read by **structural integrity tests** (hashes, column checks, zero patient/code overlap with train, year checks) using only the `code`, `group`, `year` and `site` columns. They **must never be used to train, tune, select or evaluate a model** outside the final evaluation script. The same applies to the external-site partitions (DRIAMS-B/C/D).
- Splits are versioned in `data/splits/`. Do not regenerate or modify them without team agreement and a logbook entry.
- I is merged with R; intrinsically resistant combinations are excluded.
- Metrics: AUPRC, sensitivity at fixed specificity and calibration (ECE, Brier), not just AUROC. Report uncertainty over several seeds/folds (mean +- std) or bootstrap.
- Fair comparisons: same pipeline, same data reductions, same tuning effort for every method.
- Interpretability is a hypothesis: validate with sanity checks and domain knowledge before claiming anything.
- Fixed, logged seeds. Every experiment is launched from a YAML in `configs/`.
- Never commit DRIAMS data, credentials or large files (> 1 MB).

## Code rules
- Reusable code lives in `src/amr_maldi/`; notebooks are exploration only and nothing important depends on them.
- Every new function in `src/` gets a test in `tests/`. Every fixed bug gets a test that reproduces it.
- Small, focused changes (one idea per PR). No refactors mixed with features.
- If something fails, never disable or delete tests/linters to make it pass: fix the cause.
