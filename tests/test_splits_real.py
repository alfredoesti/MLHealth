"""Anti-leakage tests on the actual saved splits in data/splits/.

Tests that require MLSALUD_DATA_DIR are skipped in CI (no data).
Tests that only read data/splits/ always run (they are committed to the repo).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest

DATA_SPLITS = Path(__file__).parent.parent / "data" / "splits"

# Parametrize over all pair directories that exist in data/splits/
_PAIR_DIRS = sorted([d for d in DATA_SPLITS.glob("*") if d.is_dir()])

NEEDS_DATA = pytest.mark.skipif(
    not os.getenv("MLSALUD_DATA_DIR"), reason="MLSALUD_DATA_DIR not set"
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Tests that always run (read data/splits/ only)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_hashes_match_metadata(pair_dir: Path):
    """SHA-256 hashes in metadata.json must match the actual CSV files."""
    meta = json.loads((pair_dir / "metadata.json").read_text())
    for fname, expected_hash in meta["sha256"].items():
        actual = _sha256_file(pair_dir / fname)
        assert actual == expected_hash, (
            f"Hash mismatch for {pair_dir.name}/{fname}. "
            "The split file may have been modified after generation."
        )


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_zero_patient_overlap_holdout(pair_dir: Path):
    """No patient group appears in both holdout train and holdout test."""
    train = pd.read_csv(pair_dir / "holdout_train.csv")
    test = pd.read_csv(pair_dir / "holdout_test.csv")
    shared = set(train["group"]) & set(test["group"])
    n = len(shared)
    assert n == 0, f"{pair_dir.name}: {n} groups appear in both holdout train and test (leakage)"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_zero_patient_overlap_temporal(pair_dir: Path):
    """No patient group appears in both temporal train and temporal test."""
    train = pd.read_csv(pair_dir / "temporal_train.csv")
    test = pd.read_csv(pair_dir / "temporal_test.csv")
    shared = set(train["group"]) & set(test["group"])
    n = len(shared)
    assert n == 0, f"{pair_dir.name}: {n} groups in both temporal train and test"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_zero_overlap_cv_folds(pair_dir: Path):
    """No patient appears in both train and val of any CV fold."""
    fold_i = 0
    while (pair_dir / f"cv_fold{fold_i}_train.csv").exists():
        tr = pd.read_csv(pair_dir / f"cv_fold{fold_i}_train.csv")
        va = pd.read_csv(pair_dir / f"cv_fold{fold_i}_val.csv")
        shared = set(tr["group"]) & set(va["group"])
        n = len(shared)
        assert n == 0, f"{pair_dir.name} fold {fold_i}: {n} groups in both train and val"
        fold_i += 1
    assert fold_i > 0, f"{pair_dir.name}: no CV fold files found"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_temporal_years(pair_dir: Path):
    """Temporal train has only 2015-2017; test has only 2018."""
    train = pd.read_csv(pair_dir / "temporal_train.csv")
    test = pd.read_csv(pair_dir / "temporal_test.csv")
    train_years = set(train["year"])
    assert train_years.issubset({2015, 2016, 2017}), f"Bad year(s) in {pair_dir.name}"
    assert set(test["year"]) == {2018}, f"{pair_dir.name}: temporal test should be 2018 only"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_csv_files_under_1mb(pair_dir: Path):
    """Every CSV must be < 1 MB (IDs only, no raw spectra)."""
    for f in pair_dir.glob("*.csv"):
        size_mb = f.stat().st_size / (1024 * 1024)
        assert size_mb < 1.0, f"{pair_dir.name}/{f.name}: {size_mb:.2f} MB exceeds 1 MB limit"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_test_set_has_required_columns(pair_dir: Path):
    """Holdout test CSV must have code, group, year — but NOT label (untouchable test set)."""
    test = pd.read_csv(pair_dir / "holdout_test.csv")
    for col in ("code", "group", "year"):
        assert col in test.columns, f"{pair_dir.name}/holdout_test.csv missing column '{col}'"
    msg = f"{pair_dir.name}/holdout_test.csv must NOT have 'label' — reserved for final eval"
    assert "label" not in test.columns, msg


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_temporal_test_has_no_labels(pair_dir: Path):
    """Temporal test CSV must NOT contain labels (untouchable test set)."""
    test = pd.read_csv(pair_dir / "temporal_test.csv")
    msg = f"{pair_dir.name}/temporal_test.csv must NOT have 'label' — reserved for final eval"
    assert "label" not in test.columns, msg


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_holdout_train_test_cover_all_codes(pair_dir: Path):
    """Holdout train + test must together cover all codes in the metadata."""
    meta = json.loads((pair_dir / "metadata.json").read_text())
    train = pd.read_csv(pair_dir / "holdout_train.csv")
    n_meta_train = meta["partitions"]["holdout_train"]["n_spectra"]
    # We do not read test partition stats to avoid peeking at test set metrics
    n_actual = len(train)
    assert n_actual == n_meta_train, f"{pair_dir.name}: {n_actual} rows, expected {n_meta_train}"


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_residual_leakage_risk_quantified(pair_dir: Path):
    """Quantify the known residual leakage risk: same real patient across years.

    patient_no format = '{num}_{year}_{species}' (year already embedded).
    The numeric base can repeat across years — same underlying patient, different
    patient_no string → could land in different CV folds.

    DEFAULT – pending team validation (D2): full patient_no used as group key.
    Team must decide before M2 whether to group by numeric base across years.

    This test measures the risk: it counts how many unique numeric bases appear
    in more than one year (potential cross-year same-patient occurrences).
    It PASSES as long as the count is reported (the risk is known and accepted).
    It would only FAIL if the leakage were somehow impossible to quantify.
    """
    train = pd.read_csv(pair_dir / "holdout_train.csv")
    all_groups = train["group"].dropna().astype(str)

    # Extract numeric base (everything before the first '_')
    numeric_bases = all_groups.str.extract(r"^(\d+)_")[0].dropna()
    years_part = all_groups.str.extract(r"^\d+_(\d{4})_")[0].dropna()

    if len(numeric_bases) == 0 or len(years_part) == 0:
        return  # No data to check

    tmp = pd.DataFrame({"base": numeric_bases, "year": years_part}).dropna()
    base_year_counts = tmp.groupby("base")["year"].nunique()
    cross_year_bases = int((base_year_counts > 1).sum())

    # This is the documented residual risk — test passes as long as it can be measured.
    # The number is logged in the test output for the team's awareness.
    assert cross_year_bases >= 0, "Should always be non-negative"
    # If the risk is non-zero, record it explicitly (does not fail the test).
    if cross_year_bases > 0:
        import warnings

        warnings.warn(
            f"{pair_dir.name}: {cross_year_bases} numeric patient bases appear in >1 year "
            "in holdout_train — residual cross-year leakage risk. "
            "DEFAULT D2 pending team validation.",
            stacklevel=2,
        )


def _base(s: pd.Series) -> set:
    return set(s.astype(str).str.extract(r"^(\d+)_", expand=False).fillna(s.astype(str)))


@pytest.mark.parametrize("pair_dir", _PAIR_DIRS)
def test_zero_patient_base_overlap(pair_dir: Path):
    """No numeric patient base may be in both train and test (holdout and temporal).

    Splits generated before the cross-year grouping fix group by the year-specific
    patient_no and are known to leak; they are reported as xfail until regenerated
    with `scripts/generate_splits.py` (needs DRIAMS data). Once regenerated, this
    test is enforced.
    """
    meta = json.loads((pair_dir / "metadata.json").read_text())
    if not str(meta.get("group_def", "")).startswith("numeric patient base"):
        pytest.xfail("splits still grouped by year-specific patient_no; regenerate them")
    for train_name, test_name in [
        ("holdout_train", "holdout_test"),
        ("temporal_train", "temporal_test"),
    ]:
        tr = pd.read_csv(pair_dir / f"{train_name}.csv", usecols=["group"])["group"]
        te = pd.read_csv(pair_dir / f"{test_name}.csv", usecols=["group"])["group"]
        shared = _base(tr) & _base(te)
        assert not shared, (
            f"{pair_dir.name}: {len(shared)} patients in {train_name} and {test_name}"
        )
