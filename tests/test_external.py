"""Tests for the external-site (DRIAMS-B/C/D) test partitions.

Unit tests use synthetic data. The structural anti-leakage tests read the committed
files in data/splits/*/external/ (code/site/year only; no labels are stored there).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_maldi.external import (
    EXTERNAL_SITES,
    LOW_POWER_MIN_POSITIVES,
    external_test_codes,
    label_summary,
    labelled_site_spectra,
    record_unavailable,
    save_external_split,
)

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
EXT_DIRS = sorted(p for p in SPLITS.glob("*/external") if p.is_dir())


# ---------------------------------------------------------------- unit tests


def _clean():
    return pd.DataFrame(
        {
            "species": [
                "Escherichia coli",
                "Escherichia coli",
                "Escherichia coli",
                "MIX!Escherichia coli",
                "Escherichia coli",
                "Klebsiella pneumoniae",
                "Escherichia coli",
            ],
            "code": ["a", "b", "c", "d", "e", "f", "g"],
            "Ceftriaxone": ["R", "S", "I", "R", "-", "R", "R(1), S(1)"],
        }
    )


def test_labelled_site_spectra_rules():
    out = labelled_site_spectra(
        _clean(), ["a", "b", "c", "d", "e", "f", "g"], "Escherichia coli", "Ceftriaxone"
    )
    # a=R, b=S, c=I->R; d is MIX!, e untested, f other species, g mixed
    assert dict(zip(out["code"], out["label"], strict=True)) == {"a": 1.0, "b": 0.0, "c": 1.0}


def test_labelled_site_spectra_requires_binned_file():
    out = labelled_site_spectra(_clean(), ["b"], "Escherichia coli", "Ceftriaxone")
    assert list(out["code"]) == ["b"]


def test_labelled_site_spectra_missing_drug_column():
    out = labelled_site_spectra(_clean(), ["a"], "Escherichia coli", "Oxacillin")
    assert out.empty


def test_labelled_site_spectra_duplicate_codes():
    clean = pd.concat([_clean().iloc[:1]] * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        labelled_site_spectra(clean, ["a"], "Escherichia coli", "Ceftriaxone")


def test_labelled_site_spectra_excludes_intrinsic_resistance():
    clean = pd.DataFrame(
        {"species": ["Klebsiella pneumoniae"], "code": ["a"], "Ampicillin-Amoxicillin": ["R"]}
    )
    sp, drug = "Klebsiella pneumoniae", "Ampicillin-Amoxicillin"
    assert labelled_site_spectra(clean, ["a"], sp, drug).empty


def test_external_test_codes():
    codes = external_test_codes(["x", "y"], ["a", "b"], "B")
    assert list(codes) == ["a", "b"]


def test_external_test_codes_rejects_overlap():
    with pytest.raises(ValueError, match="shared"):
        external_test_codes(["x", "a"], ["a", "b"], "C")


def test_label_summary_low_power():
    y = np.array([1] * (LOW_POWER_MIN_POSITIVES - 1) + [0] * 100)
    s = label_summary(y)
    assert s["n_resistant"] == LOW_POWER_MIN_POSITIVES - 1 and s["low_power"]
    assert not label_summary(np.array([1] * LOW_POWER_MIN_POSITIVES))["low_power"]


def test_save_external_split_and_unavailable(tmp_path):
    meta = save_external_split(tmp_path, "B", np.array(["a", "b"]), {"n_resistant": 1}, {"k": 1})
    raw = (tmp_path / "B_test.csv").read_bytes()
    assert b"\r" not in raw
    assert meta["sha256"]["B_test.csv"] == hashlib.sha256(raw).hexdigest()
    assert list(pd.read_csv(tmp_path / "B_test.csv").columns) == ["code", "site", "year"]
    meta = record_unavailable(tmp_path, "D", "no results", {"k": 1})
    assert meta["sites"]["D"]["available"] is False and "B" in meta["sites"]
    assert "generated_date" in record_unavailable(tmp_path / "x", "B", "none", {})


# ------------------------------------- structural anti-leakage (committed files)


def test_external_dirs_exist():
    assert len(EXT_DIRS) == 3


@pytest.mark.parametrize("ext_dir", EXT_DIRS, ids=lambda p: p.parent.name)
def test_external_hashes_match(ext_dir):
    meta = json.loads((ext_dir / "metadata.json").read_text(encoding="utf-8"))
    for fname, expected in meta["sha256"].items():
        assert hashlib.sha256((ext_dir / fname).read_bytes()).hexdigest() == expected, fname


@pytest.mark.parametrize("ext_dir", EXT_DIRS, ids=lambda p: p.parent.name)
def test_external_structure_and_no_labels(ext_dir):
    meta = json.loads((ext_dir / "metadata.json").read_text(encoding="utf-8"))
    assert set(meta["sites"]) == set(EXTERNAL_SITES)
    assert "patient_no" in meta["group_def"] and "bootstrap" in meta["group_def"]
    for site, info in meta["sites"].items():
        f = ext_dir / f"{site}_test.csv"
        if info.get("available") is False:
            assert not f.exists()
            continue
        assert f.stat().st_size < 1024 * 1024
        df = pd.read_csv(f)
        assert list(df.columns) == ["code", "site", "year"], "external test CSVs carry no labels"
        assert (df["site"] == site).all() and (df["year"] == 2018).all()
        assert not df["code"].duplicated().any()
        assert len(df) == info["n_spectra"]
        assert info["low_power"] == (info["n_resistant"] < LOW_POWER_MIN_POSITIVES)


@pytest.mark.parametrize("ext_dir", EXT_DIRS, ids=lambda p: p.parent.name)
def test_external_codes_disjoint_from_driams_a(ext_dir):
    """No external spectrum may appear in any DRIAMS-A partition (train, CV, test)."""
    a_codes = set()
    for f in ext_dir.parent.glob("*.csv"):
        a_codes |= set(pd.read_csv(f, usecols=["code"])["code"])
    seen = set()
    for f in ext_dir.glob("*_test.csv"):
        codes = set(pd.read_csv(f, usecols=["code"])["code"])
        assert not codes & a_codes, f"{f.name} shares codes with DRIAMS-A"
        assert not codes & seen, f"{f.name} shares codes with another site"
        seen |= codes


def test_proxy_labels_use_first_valid_column_in_order():
    from amr_maldi.external import label_columns, site_labels

    assert label_columns("Staphylococcus aureus", "Oxacillin", "D") == (
        "Cefoxitin_screen",
        "Cefoxitin",
    )
    assert label_columns("Staphylococcus aureus", "Oxacillin", "B") == ("Oxacillin",)
    t = pd.DataFrame(
        {
            "species": ["Staphylococcus aureus"] * 4,
            "code": list("wxyz"),
            "Cefoxitin_screen": ["R", "-", "S", None],
            "Cefoxitin": ["S", "R", "R", "-"],
        }
    )
    lab = site_labels(t, "Staphylococcus aureus", ("Cefoxitin_screen", "Cefoxitin"))
    assert lab.tolist()[:3] == [1.0, 1.0, 0.0] and pd.isna(lab.iloc[3])
    out = labelled_site_spectra(
        t, list("wxyz"), "Staphylococcus aureus", "Oxacillin", ("Cefoxitin_screen", "Cefoxitin")
    )
    assert out["code"].tolist() == ["w", "x", "y"]


def test_proxy_needs_enough_spectra_per_class():
    from amr_maldi.external import PROXY_MIN_PER_CLASS, proxy_sufficient

    n = PROXY_MIN_PER_CLASS
    assert proxy_sufficient({"n_resistant": n, "n_susceptible": n})
    assert not proxy_sufficient({"n_resistant": n - 1, "n_susceptible": 500})
    assert not proxy_sufficient({"n_resistant": 500, "n_susceptible": n - 1})
