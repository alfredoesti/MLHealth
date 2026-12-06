"""Optional compute budget ("reduced mode") applied identically to every method.

The project statement allows smaller models, fewer epochs or a subset of the data
as long as the reduction is stated explicitly and applied to every compared method.
A config may contain:

    budget:
      train_fraction: 0.5   # keep this fraction of TRAINING patients (eval sets untouched)
      max_epochs: 10        # cap for epoch-based models (cnn1d max_epochs, mlp max_iter)
      n_iter: 4             # override the shared tuning budget (tuning.n_iter)

Without a `budget` key nothing changes. The budget is stored in every run_info.json
(as part of the config), so reduced runs are always identifiable.
"""

from __future__ import annotations

import copy

import numpy as np

BUDGET_KEYS = ("train_fraction", "max_epochs", "n_iter")
# Epoch-like parameter of each model that `max_epochs` caps.
EPOCH_PARAMS = {"cnn1d": "max_epochs", "mlp": "max_iter"}


def apply_budget(cfg: dict) -> dict:
    """Return a copy of `cfg` with the epoch and tuning caps of `cfg['budget']` applied.

    The same caps are applied to every model in the config. `train_fraction` is not
    applied here (it acts on training indices, see `subsample_train`).
    """
    cfg = copy.deepcopy(cfg)
    budget = cfg.get("budget") or {}
    unknown = set(budget) - set(BUDGET_KEYS)
    if unknown:
        raise ValueError(f"Unknown budget keys {sorted(unknown)}; allowed: {BUDGET_KEYS}")
    frac = budget.get("train_fraction", 1.0)
    if not 0.0 < float(frac) <= 1.0:
        raise ValueError("budget.train_fraction must be in (0, 1]")
    if "max_epochs" in budget:
        cap = int(budget["max_epochs"])
        models = cfg.get("models") or {}
        for name in list(models):
            param = EPOCH_PARAMS.get(name)
            if param is None:
                continue
            spec = models[name] if models[name] is not None else {}
            models[name] = spec
            if "space" in spec:
                if spec.get("fixed") is None:
                    spec["fixed"] = {}
                target = spec["fixed"]
            else:
                target = spec
            target[param] = min(int(target.get(param, cap)), cap)
    if "n_iter" in budget:
        if "tuning" not in cfg:
            raise ValueError("budget.n_iter given but the config has no 'tuning' section")
        cfg["tuning"]["n_iter"] = int(budget["n_iter"])
    return cfg


def train_fraction(cfg: dict) -> float:
    """The training-patient fraction of the config's budget (1.0 if none)."""
    return float((cfg.get("budget") or {}).get("train_fraction", 1.0))


def subsample_train(
    train_idx: np.ndarray, groups: np.ndarray, fraction: float, seed: int
) -> np.ndarray:
    """Keep a random `fraction` of the patients in `train_idx` (all their spectra).

    Whole patient groups are kept or dropped, so the patient-level split is preserved.
    Returns sorted positions. fraction=1 returns `train_idx` unchanged.
    """
    train_idx = np.asarray(train_idx)
    if fraction >= 1.0:
        return train_idx
    g = np.asarray(groups)[train_idx]
    uniq = np.unique(g)
    n_keep = max(1, int(round(fraction * len(uniq))))
    keep = np.random.default_rng(seed).choice(uniq, size=n_keep, replace=False)
    return np.sort(train_idx[np.isin(g, keep)])
