# How we work

All text in this repo (code, comments, docs, commits, PRs, logbook) is in English.

## Flow
1. Pick or create an issue (one concrete task, with an owner).
2. Branch from `main`: `feat/...`, `fix/...`, `exp/...`, `docs/...`.
3. Work in small commits (imperative English messages: `Add stratified patient split`).
4. `make check` green (lint + tests). `pre-commit` covers part of it automatically.
6. Open a PR using the template. Another person reviews and merges it (squash). Nobody merges their own PR.
7. Close the session by updating `docs/BITACORA.md` and `docs/MILESTONES.md`.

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
