import numpy as np
import pytest

from amr_maldi.splits import assert_no_group_overlap, group_kfold, temporal_split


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
