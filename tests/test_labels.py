"""Tests for amr_maldi.labels — covers all edge cases including rare ones."""

import numpy as np
import pandas as pd
import pytest

from amr_maldi.labels import apply_labels, label_counts, parse_label

# ---------------------------------------------------------------------------
# parse_label
# ---------------------------------------------------------------------------


def test_R_gives_1():
    assert parse_label("R") == 1


def test_S_gives_0():
    assert parse_label("S") == 0


def test_I_gives_1_by_default():
    assert parse_label("I") == 1


def test_I_gives_None_when_drop_intermediate():
    assert parse_label("I", drop_intermediate=True) is None


def test_dash_gives_None():
    assert parse_label("-") is None


def test_nan_float_gives_None():
    assert parse_label(float("nan")) is None


def test_None_gives_None():
    assert parse_label(None) is None


def test_numpy_nan_gives_None():
    assert parse_label(np.nan) is None


def test_mixed_RS_gives_None():
    assert parse_label("R(1), S(1)") is None


def test_mixed_IS_gives_None():
    assert parse_label("I(1), S(1)") is None


def test_mixed_R2S0_gives_None():
    assert parse_label("R(2), S(0)") is None


def test_mixed_multiple_entries_gives_None():
    assert parse_label("R(3), S(2), I(1)") is None


def test_unknown_string_gives_None():
    assert parse_label("X") is None


def test_empty_string_gives_None():
    assert parse_label("") is None


def test_whitespace_stripped():
    assert parse_label("  R  ") == 1
    assert parse_label("  S  ") == 0


# ---------------------------------------------------------------------------
# label_counts
# ---------------------------------------------------------------------------


def _make_df(values: list) -> pd.DataFrame:
    return pd.DataFrame({"drug": values})


def test_label_counts_basic():
    df = _make_df(["R", "S", "I", "-", float("nan"), "R(1), S(1)"])
    c = label_counts(df, "drug")
    assert c["R"] == 1
    assert c["S"] == 1
    assert c["I"] == 1
    assert c["not_tested"] == 2  # '-' + NaN
    assert c["mixed"] == 1
    assert c["total"] == 6


def test_label_counts_missing_column():
    df = pd.DataFrame({"other": ["R", "S"]})
    c = label_counts(df, "drug")
    assert c["R"] == 0
    assert c["total"] == 2


def test_label_counts_all_R():
    df = _make_df(["R"] * 5)
    c = label_counts(df, "drug")
    assert c["R"] == 5
    assert c["S"] == 0


# ---------------------------------------------------------------------------
# apply_labels
# ---------------------------------------------------------------------------


def _make_species_df(species_vals, drug_vals):
    return pd.DataFrame({"species": species_vals, "drug": drug_vals})


def test_apply_labels_basic():
    df = pd.DataFrame(
        {
            "species": ["Escherichia coli"] * 4,
            "drug": ["R", "S", "I", "-"],
        }
    )
    result = apply_labels(df, "species", "drug", "Escherichia coli")
    assert float(result.iloc[0]) == pytest.approx(1.0)
    assert float(result.iloc[1]) == pytest.approx(0.0)
    assert float(result.iloc[2]) == pytest.approx(1.0)  # I → 1
    assert pd.isna(result.iloc[3])


def test_apply_labels_I_dropped():
    df = pd.DataFrame({"species": ["Staphylococcus aureus"] * 3, "drug": ["R", "I", "S"]})
    result = apply_labels(df, "species", "drug", "Staphylococcus aureus", drop_intermediate=True)
    assert float(result.iloc[0]) == pytest.approx(1.0)
    assert pd.isna(result.iloc[1])


def test_apply_labels_missing_drug_column():
    df = pd.DataFrame({"species": ["X"], "other": ["R"]})
    result = apply_labels(df, "species", "drug", "X")
    assert pd.isna(result.iloc[0])


def test_apply_labels_intrinsic_excluded():
    df = pd.DataFrame(
        {
            "species": ["Klebsiella pneumoniae"] * 3,
            "Ampicillin-Amoxicillin": ["R", "S", "I"],
        }
    )
    result = apply_labels(
        df,
        "species",
        "Ampicillin-Amoxicillin",
        "Klebsiella pneumoniae",
        exclude_intrinsic=True,
    )
    assert all(pd.isna(v) for v in result)


def test_apply_labels_intrinsic_not_excluded_when_flag_false():
    df = pd.DataFrame(
        {
            "species": ["Klebsiella pneumoniae"] * 2,
            "Ampicillin-Amoxicillin": ["R", "S"],
        }
    )
    result = apply_labels(
        df,
        "species",
        "Ampicillin-Amoxicillin",
        "Klebsiella pneumoniae",
        exclude_intrinsic=False,
    )
    assert float(result.iloc[0]) == pytest.approx(1.0)
    assert float(result.iloc[1]) == pytest.approx(0.0)


def test_ecoli_ampicillin_is_not_intrinsic():
    """Regression: E. coli / ampicillin was wrongly listed as intrinsic resistance."""
    from amr_maldi.labels import INTRINSIC_RESISTANCE

    assert ("Escherichia coli", "Ampicillin-Amoxicillin") not in INTRINSIC_RESISTANCE
    df = pd.DataFrame({"species": ["Escherichia coli"] * 2, "Ampicillin-Amoxicillin": ["R", "S"]})
    result = apply_labels(df, "species", "Ampicillin-Amoxicillin", "Escherichia coli")
    assert list(result) == [1.0, 0.0]


def test_kpneumoniae_ampicillin_is_intrinsic():
    from amr_maldi.labels import INTRINSIC_RESISTANCE

    assert ("Klebsiella pneumoniae", "Ampicillin-Amoxicillin") in INTRINSIC_RESISTANCE


def test_project_pairs_are_not_intrinsic():
    from amr_maldi.labels import INTRINSIC_RESISTANCE

    for pair in [
        ("Staphylococcus aureus", "Oxacillin"),
        ("Escherichia coli", "Ceftriaxone"),
        ("Klebsiella pneumoniae", "Ceftriaxone"),
    ]:
        assert pair not in INTRINSIC_RESISTANCE


def test_intrinsic_list_follows_eucast_v1_2_for_the_three_species():
    from amr_maldi.labels import INTRINSIC_RESISTANCE as IR

    sa, ec, kp = "Staphylococcus aureus", "Escherichia coli", "Klebsiella pneumoniae"
    # Gram-positive header and rule 4.5
    for d in (
        "Aztreonam",
        "Temocillin",
        "Colistin",
        "Polymyxin B",
        "Nalidixic acid",
        "Ceftazidime",
    ):
        assert (sa, d) in IR
    # Enterobacterales header (macrolides except azithromycin)
    for d in (
        "Penicillin",
        "Vancomycin",
        "Fusidic acid",
        "Erythromycin",
        "Clindamycin",
        "Rifampicin",
        "Linezolid",
    ):
        assert (ec, d) in IR and (kp, d) in IR
    assert (ec, "Azithromycin") not in IR
    # rule 1.7 only for K. pneumoniae
    assert (kp, "Ticarcillin") in IR and (ec, "Ticarcillin") not in IR
    # none of the project pairs is excluded
    for pair in (
        (sa, "Oxacillin"),
        (ec, "Ceftriaxone"),
        (kp, "Ceftriaxone"),
        (sa, "Cefoxitin"),
        (sa, "Cefoxitin_screen"),
    ):
        assert pair not in IR
