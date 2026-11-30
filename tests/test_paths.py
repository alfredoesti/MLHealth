"""Tests for amr_maldi.paths."""

import pytest

from amr_maldi.paths import binned_spectrum, clean_csv, get_data_dir, site_dir, strat_csv, year_dir


def _make_fake_tree(tmp_path):
    """Create a minimal fake DRIAMS directory tree."""
    root = tmp_path / "DRIAMS"
    for site in ("A",):
        for dtype in ("id", "binned_6000"):
            for year in (2015, 2016, 2017, 2018):
                d = root / f"DRIAMS-{site}" / dtype / str(year)
                d.mkdir(parents=True, exist_ok=True)
                if dtype == "id":
                    (d / f"{year}_strat.csv").write_text("code,species\n")
                    (d / f"{year}_clean.csv").write_text("code,species\n")
                else:
                    (d / f"{year}_binned_6000.csv").write_text("code\n")
    return root


def test_get_data_dir_raises_when_unset(monkeypatch):
    monkeypatch.delenv("MLSALUD_DATA_DIR", raising=False)
    with pytest.raises(EnvironmentError, match="MLSALUD_DATA_DIR"):
        get_data_dir()


def test_get_data_dir_returns_path(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    assert get_data_dir() == tmp_path


def test_site_dir_no_validate(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    p = site_dir("A", validate=False)
    assert p == tmp_path / "DRIAMS-A"


def test_site_dir_validate_raises_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        site_dir("A", validate=True)


def test_year_dir_correct_path(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    p = year_dir(2016, "A", "id", validate=False)
    assert p == tmp_path / "DRIAMS-A" / "id" / "2016"


def test_strat_csv_path(monkeypatch, tmp_path):
    root = _make_fake_tree(tmp_path)
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(root))
    p = strat_csv(2015, validate=True)
    assert p.is_file()
    assert p.name == "2015_strat.csv"


def test_clean_csv_path(monkeypatch, tmp_path):
    root = _make_fake_tree(tmp_path)
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(root))
    p = clean_csv(2017, validate=True)
    assert p.is_file()
    assert p.name == "2017_clean.csv"


def test_binned_spectrum_path(monkeypatch, tmp_path):
    """Regression: binned spectra are one {code}.txt per spectrum, not a per-year CSV."""
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    f = tmp_path / "DRIAMS-B" / "binned_6000" / "2018" / "abc_MALDI1.txt"
    f.parent.mkdir(parents=True)
    f.write_text("bin_index binned_intensity")
    p = binned_spectrum("abc_MALDI1", 2018, site="B", validate=True)
    assert p == f


def test_binned_spectrum_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        binned_spectrum("nope", 2018, validate=True)


def test_validate_raises_for_missing_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MLSALUD_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        strat_csv(2015, validate=True)
