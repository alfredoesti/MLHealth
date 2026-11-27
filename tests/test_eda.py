"""Tests for amr_maldi.eda using synthetic DataFrames."""

import math

import pandas as pd
import pytest

from amr_maldi.eda import (
    preprocessed_without_antibiogram,
    prevalence_by_year,
    spectra_per_patient_stats,
    spectrum_counts_per_year,
    workstation_counts,
)


def _make_df(n=10, seed=0):
    rng = __import__("numpy").random.default_rng(seed)
    return pd.DataFrame(
        {
            "code": [f"c{i}" for i in range(n)],
            "species": rng.choice(["Escherichia coli", "Staphylococcus aureus"], n),
            "patient_no": [f"{rng.integers(1, 5)}_2015_Escherichia coli" for _ in range(n)],
            "workstation": rng.choice(["WS1", "WS2"], n),
            "Oxacillin": rng.choice(["R", "S", "I", "-"], n),
        }
    )


def test_spectrum_counts_per_year_basic():
    dfs = {2015: _make_df(10), 2016: _make_df(20)}
    result = spectrum_counts_per_year(dfs)
    assert result.loc[2015, "total_spectra"] == 10
    assert result.loc[2016, "total_spectra"] == 20
    assert "unique_patients" in result.columns


def test_spectrum_counts_sorted():
    dfs = {2017: _make_df(5), 2015: _make_df(8)}
    result = spectrum_counts_per_year(dfs)
    assert list(result.index) == [2015, 2017]


def test_spectra_per_patient_stats():
    df = pd.DataFrame(
        {
            "patient_no": ["p1", "p1", "p1", "p2", "p2", "p3"],
        }
    )
    s = spectra_per_patient_stats(df)
    assert s["max"] == 3
    assert s["median"] == pytest.approx(2.0)
    assert "p95" in s


def test_spectra_per_patient_no_column():
    df = pd.DataFrame({"x": [1, 2, 3]})
    s = spectra_per_patient_stats(df)
    assert s["mean"] == 0.0


def test_prevalence_by_year_basic():
    df1 = pd.DataFrame(
        {"species": ["Staphylococcus aureus"] * 4, "Oxacillin": ["R", "S", "S", "R"]}
    )
    df2 = pd.DataFrame({"species": ["Staphylococcus aureus"] * 2, "Oxacillin": ["R", "S"]})
    result = prevalence_by_year({2015: df1, 2016: df2}, "Staphylococcus aureus", "Oxacillin")
    assert result.loc[2015, "n_R"] == 2
    assert result.loc[2015, "n_S"] == 2
    assert result.loc[2015, "prevalence_R"] == pytest.approx(0.5)
    assert result.loc[2016, "n_tested"] == 2


def test_prevalence_by_year_filters_species():
    df = pd.DataFrame(
        {
            "species": ["Staphylococcus aureus", "Escherichia coli"],
            "Oxacillin": ["R", "S"],
        }
    )
    result = prevalence_by_year({2015: df}, "Staphylococcus aureus", "Oxacillin")
    assert result.loc[2015, "n_R"] == 1
    assert result.loc[2015, "n_S"] == 0


def test_workstation_counts_basic():
    df1 = pd.DataFrame({"workstation": ["A", "A", "B"]})
    df2 = pd.DataFrame({"workstation": ["A", "C"]})
    result = workstation_counts({2015: df1, 2016: df2})
    assert result.loc["A", 2015] == 2
    assert result.loc["B", 2015] == 1
    assert result.loc["C", 2015] == 0


def test_preprocessed_without_antibiogram():
    r = preprocessed_without_antibiogram(145341, 111257)
    assert r["preprocessed_total"] == 145341
    assert r["labelled"] == 111257
    assert r["without_antibiogram"] == 145341 - 111257
    assert 0 < r["fraction_without"] < 1


def test_preprocessed_without_antibiogram_zero_total():
    r = preprocessed_without_antibiogram(0, 0)
    assert math.isnan(r["fraction_without"])
