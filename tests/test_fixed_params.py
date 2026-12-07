"""Tests for per-pair fixed hyper-parameters (selection rule, config resolution)."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest
import yaml

from amr_maldi.data import REPO_ROOT
from amr_maldi.fixed_params import (
    models_block,
    pair_key,
    resolve_models,
    select_from_cv,
    select_from_temporal,
)

SA = {"species": "Staphylococcus aureus", "drug": "Oxacillin"}
EC = {"species": "Escherichia coli", "drug": "Ceftriaxone"}


def _per_fold():
    rows = []
    for fold, (inner, c) in enumerate([(0.70, 0.1), (0.80, 1.0), (0.75, 10.0)]):
        rows.append(
            {
                **SA,
                "model": "logreg",
                "fold": fold,
                "inner_auprc": inner,
                "best_params": json.dumps({"C": c}),
            }
        )
        rows.append(
            {
                **EC,
                "model": "logreg",
                "fold": fold,
                "inner_auprc": 1 - inner,
                "best_params": json.dumps({"C": c}),
            }
        )
    return pd.DataFrame(rows)


def test_select_from_cv_takes_best_inner_auprc_per_pair_and_adds_fixed():
    sel = select_from_cv(_per_fold(), {"logreg": {"max_iter": 2000}})
    assert sel[pair_key(**SA)]["logreg"] == {"max_iter": 2000, "C": 1.0}
    assert sel[pair_key(**EC)]["logreg"] == {"max_iter": 2000, "C": 0.1}


def test_select_from_temporal_requires_a_single_choice():
    df = pd.DataFrame(
        [
            {
                **SA,
                "model": "mlp",
                "eval_set": e,
                "best_params": json.dumps({"hidden_layer_sizes": [128]}),
            }
            for e in ("in_time", "out_of_time")
        ]
    )
    sel = select_from_temporal(df, {"mlp": {"early_stopping": True}})
    assert sel[pair_key(**SA)]["mlp"] == {"early_stopping": True, "hidden_layer_sizes": [128]}
    df.loc[1, "best_params"] = json.dumps({"hidden_layer_sizes": [256]})
    with pytest.raises(ValueError):
        select_from_temporal(df)


def test_resolve_models_flat_tuning_and_by_pair():
    block = models_block(select_from_cv(_per_fold()))
    cfg = {**block, "lightgbm": {"n_estimators": 5}, "mlp": {"fixed": {"a": 1}, "space": {}}}
    sa = resolve_models(cfg, SA)
    assert sa == {"logreg": {"C": 1.0}, "lightgbm": {"n_estimators": 5}, "mlp": {"a": 1}}
    assert resolve_models(cfg, EC)["logreg"] == {"C": 0.1}
    with pytest.raises(KeyError):
        resolve_models(cfg, {"species": "Other", "drug": "X"})
    with pytest.raises(ValueError):
        resolve_models(cfg, None)


def test_repo_configs_have_parameters_for_every_pair_and_model():
    for name in ("m4_adaptation_temporal", "m4_adaptation_hospital", "m6_interpret"):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / f"{name}.yaml").read_text())
        assert list(cfg)[-1] == "models"
        for pair in cfg["pairs"]:
            params = resolve_models(cfg["models"], pair)
            assert set(params) == {"logreg", "lightgbm", "mlp", "pike_gp", "cnn1d"}
            assert all(params.values())


def test_select_fixed_params_script_rewrites_only_the_models_block(tmp_path):
    run = tmp_path / "baseline_tuned"
    run.mkdir()
    _per_fold().to_csv(run / "cv_per_fold.csv", index=False)
    tuning = tmp_path / "tuning.yaml"
    tuning.write_text("models:\n  logreg:\n    fixed: {max_iter: 2000}\n    space: {}\n")
    target = tmp_path / "target.yaml"
    target.write_text("# header\nname: t\npairs: []\nmodels:\n  logreg: {}\n")
    script = REPO_ROOT / "scripts" / "select_fixed_params.py"
    for _ in range(2):  # idempotent
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--cv",
                str(run / "cv_per_fold.csv"),
                "--tuning-config",
                str(tuning),
                "--config",
                str(target),
            ],
            check=True,
            capture_output=True,
        )
    text = target.read_text()
    assert text.startswith("# header\nname: t\n")
    assert text.count("# Fixed per-pair") == 1
    assert "results/baseline_tuned/cv_per_fold.csv" in text
    cfg = yaml.safe_load(text)
    assert cfg["models"]["logreg"]["by_pair"][pair_key(**SA)] == {"max_iter": 2000, "C": 1.0}
