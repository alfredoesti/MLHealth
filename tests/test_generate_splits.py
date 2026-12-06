"""End-to-end test of scripts/generate_splits.py on a synthetic DRIAMS-A id table."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.splits import load_splits

SCRIPT = Path(__file__).parent.parent / "scripts" / "generate_splits.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("generate_splits", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_strat(root: Path, pairs) -> None:
    """Patients that come back in several years, with year-specific patient_no."""
    rng = np.random.default_rng(0)
    rows = []
    for species, drug in pairs:
        for p in range(150):
            resistant = rng.random() < 0.3
            for yr in rng.choice([2015, 2016, 2017, 2018], size=rng.integers(1, 4), replace=False):
                for rep in range(int(rng.integers(1, 3))):
                    rows.append(
                        {
                            "code": f"{species[:3]}{p}_{yr}_{rep}",
                            "species": species,
                            "patient_no": f"{p}_{yr}_{species}",
                            drug: "R" if resistant else "S",
                            "year": int(yr),
                        }
                    )
    df = pd.DataFrame(rows)
    for yr in (2015, 2016, 2017, 2018):
        d = root / "DRIAMS-A" / "id" / str(yr)
        d.mkdir(parents=True)
        df[df.year == yr].drop(columns="year").to_csv(d / f"{yr}_strat.csv", index=False)


def _bases(groups: pd.Series) -> set:
    return set(groups.astype(str))


def test_generate_splits_groups_patients_across_years(tmp_path, monkeypatch):
    mod = _load_script()
    root = tmp_path / "DRIAMS"
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(root))
    _fake_strat(root, mod.PAIRS)
    out_root = tmp_path / "splits"
    mod.run(output_root=out_root)

    for species, drug in mod.PAIRS:
        d = out_root / mod.pair_dirname(species, drug)
        s = load_splits(d)  # also checks hashes
        meta = json.loads((d / "metadata.json").read_text())
        assert meta["group_def"].startswith("numeric patient base")

        # Group keys are the numeric base (no year inside).
        assert not s["holdout_train"]["group"].astype(str).str.contains("_").any()

        tr, te = _bases(s["holdout_train"]["group"]), _bases(s["holdout_test"]["group"])
        assert not tr & te
        ttr, tte = _bases(s["temporal_train"]["group"]), _bases(s["temporal_test"]["group"])
        assert not ttr & tte
        assert set(s["temporal_test"]["year"]) == {2018}

        all_val = []
        prev = s["holdout_train"]["label"].mean()
        for ftr, fva in s["cv_folds"]:
            assert not _bases(ftr["group"]) & _bases(fva["group"])
            assert abs(fva["label"].mean() - prev) < 0.15  # stratified
            all_val.extend(fva["code"])
        assert sorted(all_val) == sorted(s["holdout_train"]["code"])
