import numpy as np
import pytest

from amr_maldi.splits import (
    assert_no_group_overlap,
    group_cv_on_train,
    group_kfold,
    hospital_split,
    load_splits,
    save_splits,
    stratified_group_holdout,
    temporal_split,
)


def _toy():
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 40, size=300)  # many spectra per patient (replicates)
    years = rng.integers(2015, 2019, size=300)
    return groups, years


def test_group_kfold_has_no_patient_overlap():
    groups, _ = _toy()
    for tr, va in group_kfold(groups, n_splits=5):
        assert_no_group_overlap(groups, tr, va)


def test_temporal_split_respects_time_and_patients():
    groups, years = _toy()
    tr, te = temporal_split(years, groups, test_year=2018)
    assert (years[tr] < 2018).all()
    assert (years[te] == 2018).all()
    assert_no_group_overlap(groups, tr, te)


def test_overlap_detector_catches_leakage():
    groups = np.array([1, 1, 2, 3])
    with pytest.raises(AssertionError):
        assert_no_group_overlap(groups, np.array([0, 2]), np.array([1, 3]))


# ---------------------------------------------------------------------------
# Tests for new functions (feat/m1-frozen-splits)
# ---------------------------------------------------------------------------


def _toy_groups_labels(n_groups: int = 50, n_spectra: int = 200, seed: int = 1):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_groups, size=n_spectra)
    labels = rng.choice([0.0, 1.0], size=n_spectra)
    return groups, labels


def test_stratified_group_holdout_no_overlap():
    groups, labels = _toy_groups_labels()
    train, test = stratified_group_holdout(groups, labels, test_size=0.2, seed=42)
    assert_no_group_overlap(groups, train, test)


def test_stratified_group_holdout_all_indices_covered():
    groups, labels = _toy_groups_labels()
    train, test = stratified_group_holdout(groups, labels)
    all_idx = np.sort(np.concatenate([train, test]))
    assert np.array_equal(all_idx, np.arange(len(groups)))


def test_stratified_group_holdout_size():
    rng = np.random.default_rng(7)
    groups = rng.integers(0, 100, size=1000)
    labels = rng.choice([0.0, 1.0], size=1000)
    train, test = stratified_group_holdout(groups, labels, test_size=0.2, seed=42)
    n_total = len(np.unique(groups))
    n_test = len(np.unique(groups[test]))
    # Test should be roughly 20% of groups (some variance due to stratification)
    assert 0.10 <= n_test / n_total <= 0.35


def test_group_cv_on_train_no_overlap():
    groups, labels = _toy_groups_labels()
    train, _ = stratified_group_holdout(groups, labels, seed=42)
    folds = group_cv_on_train(groups, train, n_splits=5)
    assert len(folds) == 5
    for tr, va in folds:
        assert_no_group_overlap(groups, tr, va)


def test_group_cv_on_train_global_indices():
    groups, labels = _toy_groups_labels()
    train, _ = stratified_group_holdout(groups, labels, seed=42)
    folds = group_cv_on_train(groups, train, n_splits=5)
    train_set = set(train.tolist())
    for tr, va in folds:
        assert all(i in train_set for i in tr.tolist())
        assert all(i in train_set for i in va.tolist())


def test_hospital_split_no_overlap():
    sites = np.array(["A"] * 100 + ["B"] * 50 + ["C"] * 30)
    labels = np.zeros(len(sites))
    train, test = hospital_split(sites, labels, source_site="A", target_site="B")
    assert len(train) == 100
    assert len(test) == 50
    assert_no_group_overlap(sites, train, test)


def test_hospital_split_excludes_other_sites():
    sites = np.array(["A"] * 50 + ["B"] * 30 + ["C"] * 20)
    labels = np.zeros(len(sites))
    train, test = hospital_split(sites, labels, source_site="A", target_site="C")
    assert len(train) == 50
    assert len(test) == 20


def test_save_load_splits_roundtrip(tmp_path):
    rng = np.random.default_rng(99)
    n = 60
    codes = np.array([f"code_{i}" for i in range(n)])
    groups = rng.integers(0, 20, size=n).astype(str)
    labels = rng.choice([0.0, 1.0], size=n)
    years = rng.integers(2015, 2019, size=n)

    train_idx = np.arange(0, 48)
    test_idx = np.arange(48, 60)
    cv_folds = [(train_idx[:40], train_idx[40:48])]

    save_splits(
        {
            "holdout_train": train_idx,
            "holdout_test": test_idx,
            "cv_folds": cv_folds,
            "temporal_train": train_idx[:30],
            "temporal_test": test_idx,
            "codes": codes,
            "groups": groups,
            "labels": labels,
            "years": years,
        },
        tmp_path,
        {"seed": 42, "label_rules": "R=1,S=0,I=1", "group_def": "patient_no"},
    )

    loaded = load_splits(tmp_path)
    assert len(loaded["holdout_train"]) == 48
    assert len(loaded["holdout_test"]) == 12
    assert len(loaded["cv_folds"]) == 1
    assert loaded["metadata"]["seed"] == 42
    # Train CSV has labels; test CSV must NOT have labels (untouchable test set)
    assert "label" in loaded["holdout_train"].columns
    assert "label" not in loaded["holdout_test"].columns
    assert "label" not in loaded["temporal_test"].columns


def test_load_splits_raises_on_hash_mismatch(tmp_path):
    rng = np.random.default_rng(0)
    n = 20
    codes = np.array([f"c{i}" for i in range(n)])
    groups = rng.integers(0, 5, size=n).astype(str)
    labels = rng.choice([0.0, 1.0], size=n)
    years = np.full(n, 2016)

    train_idx = np.arange(16)
    test_idx = np.arange(16, 20)
    save_splits(
        {
            "holdout_train": train_idx,
            "holdout_test": test_idx,
            "cv_folds": [(train_idx[:12], train_idx[12:16])],
            "temporal_train": train_idx,
            "temporal_test": test_idx,
            "codes": codes,
            "groups": groups,
            "labels": labels,
            "years": years,
        },
        tmp_path,
        {"seed": 0, "label_rules": "test", "group_def": "test"},
    )

    (tmp_path / "holdout_train.csv").write_text("corrupted\n")

    with pytest.raises(ValueError, match="Hash mismatch"):
        load_splits(tmp_path)


def test_save_splits_writes_lf_only(tmp_path):
    """Regression: on Windows, to_csv wrote CRLF, so hashes failed on Linux CI."""
    rng = np.random.default_rng(1)
    n = 20
    train_idx = np.arange(16)
    test_idx = np.arange(16, 20)
    save_splits(
        {
            "holdout_train": train_idx,
            "holdout_test": test_idx,
            "cv_folds": [(train_idx[:12], train_idx[12:16])],
            "temporal_train": train_idx,
            "temporal_test": test_idx,
            "codes": np.array([f"c{i}" for i in range(n)]),
            "groups": rng.integers(0, 5, size=n).astype(str),
            "labels": rng.choice([0.0, 1.0], size=n),
            "years": np.full(n, 2016),
        },
        tmp_path,
        {"seed": 0, "label_rules": "test", "group_def": "test"},
    )
    for f in tmp_path.iterdir():
        assert b"\r" not in f.read_bytes(), f"{f.name} contains CR characters"


def test_gitattributes_forces_lf_for_splits():
    """Frozen split files must be checked out with LF on every OS."""
    from pathlib import Path

    attrs = Path(__file__).resolve().parents[1] / ".gitattributes"
    assert attrs.exists()
    assert "data/splits/** text eol=lf" in attrs.read_text().splitlines()
