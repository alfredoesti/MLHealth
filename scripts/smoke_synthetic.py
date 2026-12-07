"""End-to-end smoke test on SYNTHETIC data (no DRIAMS needed, numbers are meaningless).

Usage:
    python scripts/smoke_synthetic.py --out /tmp/mlsalud_smoke

Builds a fake DRIAMS tree (`amr_maldi.synthetic`), generates splits with the real
split scripts into <out>/splits (never data/splits), and runs the development
experiments with a tiny budget into <out>/results. Use it to check that every
command works before running on the real data.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import os
from pathlib import Path

import yaml

from amr_maldi.synthetic import make_synthetic_driams

REPO = Path(__file__).resolve().parents[1]
TINY_BUDGET = {"train_fraction": 1.0, "max_epochs": 2, "n_iter": 2}
SMOKE_MODELS = ("logreg", "lightgbm", "mlp")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def small_config(path: str | Path, models=SMOKE_MODELS) -> dict:
    """A repo config restricted to a few models, with a tiny budget and bootstrap."""
    cfg = yaml.safe_load((REPO / path).read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["models"] = {k: v for k, v in cfg["models"].items() if k in models}
    cfg["budget"] = dict(TINY_BUDGET)
    if "tuning" in cfg:
        cfg["tuning"]["inner_splits"] = 3
    if "temporal" in cfg:
        cfg["temporal"]["n_boot"] = 50
    return cfg


def build_synthetic_project(out: Path, n_patients: int = 40) -> tuple[Path, Path]:
    """Fake DRIAMS under out/DRIAMS and real-script splits under out/splits."""
    data_dir = make_synthetic_driams(out / "DRIAMS", n_patients=n_patients)
    os.environ["MLSALUD_DATA_DIR"] = str(data_dir)
    splits = out / "splits"
    _load_script("generate_splits").run(splits)
    ext = _load_script("generate_external_splits")
    ext.SPLITS_DIR = splits
    ext.main()
    return data_dir, splits


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="Empty working directory")
    parser.add_argument("--n-patients", type=int, default=80)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    _, splits = build_synthetic_project(out, args.n_patients)
    results = out / "results"

    from amr_maldi.generalisation import run_temporal_dev
    from amr_maldi.run import run_experiment

    print(run_experiment(small_config("configs/baseline_tuned.yaml"), splits, results, None))
    print(run_temporal_dev(small_config("configs/m4_temporal_dev.yaml"), splits, results, None))
    from amr_maldi.trust import run_trust

    m5 = yaml.safe_load((REPO / "configs" / "m5_trust.yaml").read_text(encoding="utf-8"))
    m5["n_boot"] = 50
    m5["sources"] = [
        {
            "name": "cv_baselines",
            "kind": "cv",
            "path": str(results / "baseline_tuned" / "cv_predictions.csv"),
        },
        {
            "name": "temporal_dev",
            "kind": "temporal",
            "path": str(results / "m4_temporal_dev" / "temporal_dev_predictions.csv"),
        },
    ]
    run_trust(m5, results)

    from amr_maldi.adaptation import run_temporal_adaptation

    adapt = small_config("configs/m4_adaptation_temporal.yaml", ("logreg",))
    adapt["adaptation"].update(sizes=[0, 10, 25], n_repeats=2)
    print(run_temporal_adaptation(adapt, splits, results, None))

    from amr_maldi.interpret_run import run_interpret

    m6 = small_config("configs/m6_interpret.yaml", ("logreg",))
    m6["importance"]["lightgbm"] = {"n_estimators": 50}
    m6["shifts"] = [-2, 0, 2]
    run_interpret(m6, splits, results, None)
    print(f"Smoke run finished. Outputs in {results}")


if __name__ == "__main__":
    main()
