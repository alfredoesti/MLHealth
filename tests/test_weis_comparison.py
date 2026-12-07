from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from amr_maldi.data import REPO_ROOT
from amr_maldi.weis_comparison import (
    comparison_table,
    load_reference,
    load_summaries,
    to_markdown,
)

REF = REPO_ROOT / "configs" / "weis2022_reference.yaml"
PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]


def _summary(models=("logreg", "lightgbm", "mlp", "pike_gp")) -> pd.DataFrame:
    rows = []
    for sp, dr in PAIRS:
        for m in models:
            rows.append(
                {
                    "species": sp,
                    "drug": dr,
                    "model": m,
                    "auroc_mean": 0.80,
                    "auroc_std": 0.02,
                    "auprc_mean": 0.50,
                    "auprc_std": 0.05,
                }
            )
    return pd.DataFrame(rows)


def test_reference_covers_three_pairs_and_baselines():
    ref, source = load_reference(REF)
    assert "Weis" in source
    for sp, dr in PAIRS:
        for m in ("logreg", "lightgbm", "mlp"):
            for metric in ("auroc", "auprc"):
                sel = ref[
                    (ref.species == sp)
                    & (ref.drug == dr)
                    & (ref.model == m)
                    & (ref.metric == metric)
                ]
                assert len(sel) == 1
                assert 0 < sel.ref_mean.iloc[0] < 1 and sel.ref_std.iloc[0] >= 0
    # Abstract of the published article: best AUROC 0.80 / 0.74 / 0.74.
    best = ref[ref.metric == "auroc"].groupby("species").ref_mean.max()
    assert best.to_dict() == pytest.approx(
        {"Staphylococcus aureus": 0.80, "Escherichia coli": 0.74, "Klebsiella pneumoniae": 0.74}
    )


def test_comparison_table_diff_and_extra_methods():
    ref, _ = load_reference(REF)
    t = comparison_table(_summary(), ref)
    assert len(t) == 3 * 4 * 2
    row = t[
        (t.species == "Escherichia coli") & (t.model == "lightgbm") & (t.metric == "auroc")
    ].iloc[0]
    assert row["diff"] == pytest.approx(0.80 - 0.74)
    assert not row["within_1sd"]  # 0.06 > sqrt(0.02^2 + 0.02^2)
    pike = t[t.model == "pike_gp"]
    assert pike["ref_mean"].isna().all() and pike["within_1sd"].isna().all()


def test_comparison_table_with_prevalence_and_markdown():
    ref, source = load_reference(REF)
    prev = pd.DataFrame([{"species": sp, "drug": dr, "prevalence": 0.2} for sp, dr in PAIRS])
    t = comparison_table(_summary(), ref, prevalence=prev)
    assert (t["prevalence"] == 0.2).all()
    md = to_markdown(t, source)
    assert md.count("\n|") == len(t) + 1 and "Weis" in md


def test_load_summaries_rejects_duplicates(tmp_path):
    _summary().to_csv(tmp_path / "a.csv", index=False)
    _summary(models=("logreg",)).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_summaries([tmp_path / "a.csv", tmp_path / "b.csv"])


def test_weis_script_end_to_end(tmp_path):
    _summary(("logreg", "lightgbm", "mlp")).to_csv(tmp_path / "base.csv", index=False)
    _summary(("pike_gp",)).to_csv(tmp_path / "m3.csv", index=False)
    split = tmp_path / "splits" / "pair"
    split.mkdir(parents=True)
    meta = {
        "pair": {"species": "Escherichia coli", "drug": "Ceftriaxone"},
        "partitions": {"holdout_train": {"prevalence": 0.21}},
    }
    (split / "metadata.json").write_text(json.dumps(meta))
    out = tmp_path / "out"
    r = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "weis_comparison.py"),
            "--summary",
            str(tmp_path / "base.csv"),
            str(tmp_path / "m3.csv"),
            "--out",
            str(out),
            "--splits-dir",
            str(tmp_path / "splits"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(out / "weis_comparison.csv")
    ecoli = t.species == "Escherichia coli"
    assert (t.loc[ecoli, "prevalence"] == 0.21).all() and t.loc[~ecoli, "prevalence"].isna().all()
    assert (out / "weis_comparison.md").exists()
