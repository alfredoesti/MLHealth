"""Fixed (non-tuned) hyper-parameters per pair for runs that do not re-tune.

Adaptation (M4) and interpretability (M6) fit many models with fixed parameters. The team
rule (logbook Session 19) is to take, per pair and model, the configuration with the best
inner AUPRC from an existing tuning run:

- temporal runs: only from tuning on 2015-2016 / ``temporal_train`` (``m4_temporal_dev``),
  never from ``holdout_train``, which contains 2018 spectra of the temporal test set;
- hospital adaptation and M6: from the CV on ``holdout_train`` (``baseline_tuned`` and
  ``m3_tuned``).

In a config, a model entry is either a flat parameter dict (same for every pair) or
``{by_pair: {"<species>|<drug>": {...}}}``.
"""

from __future__ import annotations

import json

import pandas as pd


def pair_key(species: str, drug: str) -> str:
    return f"{species}|{drug}"


def _decode(params: str | dict) -> dict:
    return json.loads(params) if isinstance(params, str) else dict(params)


def select_from_cv(per_fold: pd.DataFrame, fixed: dict[str, dict] | None = None) -> dict:
    """Per (pair, model): the outer-fold winner with the highest inner AUPRC.

    Each outer fold sampled its own candidates, so only the winner of every fold has an
    inner score; the mean inner AUPRC of a configuration over folds is not available.
    ``fixed`` adds the non-searched parameters of each model (the tuning config's
    ``fixed`` block).
    """
    fixed = fixed or {}
    out: dict = {}
    for (sp, drug, model), g in per_fold.groupby(["species", "drug", "model"], sort=True):
        best = g.loc[g["inner_auprc"].idxmax()]
        params = {**fixed.get(model, {}), **_decode(best["best_params"])}
        out.setdefault(pair_key(sp, drug), {})[model] = params
    return out


def select_from_temporal(temporal_dev: pd.DataFrame, fixed: dict[str, dict] | None = None) -> dict:
    """Per (pair, model): the parameters chosen by the single tuning on the 2015-2016 pool."""
    fixed = fixed or {}
    out: dict = {}
    for (sp, drug, model), g in temporal_dev.groupby(["species", "drug", "model"], sort=True):
        chosen = g["best_params"].dropna().unique()
        if len(chosen) != 1:
            raise ValueError(f"{sp} / {drug} / {model}: expected one best_params, got {chosen}")
        out.setdefault(pair_key(sp, drug), {})[model] = {
            **fixed.get(model, {}),
            **_decode(chosen[0]),
        }
    return out


def models_block(selected: dict) -> dict:
    """Config ``models`` block ``{model: {by_pair: {pair: params}}}`` from a selection."""
    block: dict = {}
    for key, models in selected.items():
        for model, params in models.items():
            block.setdefault(model, {"by_pair": {}})["by_pair"][key] = params
    return block


def resolve_models(models_cfg: dict | None, pair: dict | None = None) -> dict[str, dict]:
    """Fixed parameters per model for one pair.

    Accepts flat dicts, ``{fixed, space}`` tuning entries (``fixed`` is used) and
    ``{by_pair: ...}`` entries; a ``by_pair`` entry without the pair raises.
    """
    out = {}
    for name, spec in (models_cfg or {}).items():
        spec = spec or {}
        if "by_pair" in spec:
            if pair is None:
                raise ValueError(f"model '{name}' has per-pair parameters: a pair is needed")
            key = pair_key(pair["species"], pair["drug"])
            if key not in spec["by_pair"]:
                raise KeyError(f"model '{name}' has no parameters for pair '{key}'")
            out[name] = dict(spec["by_pair"][key])
        elif "space" in spec:
            out[name] = dict(spec.get("fixed", {}))
        else:
            out[name] = dict(spec)
    return out
