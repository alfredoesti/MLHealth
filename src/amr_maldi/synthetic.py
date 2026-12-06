"""Synthetic DRIAMS-like data for smoke tests (NO real data, NO scientific value).

Writes a fake DRIAMS tree with the same layout the real loaders expect:

    <root>/DRIAMS-A/id/{year}/{year}_strat.csv        (code, species, patient_no, drugs)
    <root>/DRIAMS-A/binned_6000/{year}/{code}.txt     ('bin_index binned_intensity')
    <root>/DRIAMS-B/id/2018/2018_clean.csv            (code, species, drugs; no patient)
    <root>/DRIAMS-{B,C,D}/binned_6000/2018/{code}.txt

Built-in structure, so that every analysis has something to find:
  - resistance adds peaks at known bins (for S. aureus: bin 138, i.e. m/z ~2415, the
    PSM-mec peak reported for MRSA);
  - each year adds a small "batch" peak whose height grows with the year (a shortcut
    the year-prediction test should detect);
  - DRIAMS-B/C/D spectra are shifted by `site_shift` bins (mass-calibration offset).
Use it to check that the pipeline runs end to end before the real data arrive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.data import N_BINS

MZ_MIN, BIN_WIDTH = 2000.0, 3.0

PAIRS = (
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
)
SPECIES_PEAKS = {
    "Staphylococcus aureus": (400, 1200, 2100),
    "Escherichia coli": (700, 1500, 2600),
    "Klebsiella pneumoniae": (900, 1700, 2800),
}
RESISTANCE_PEAKS = {
    "Staphylococcus aureus": (138, 1650),  # bin 138 = m/z 2414-2417 (PSM-mec)
    "Escherichia coli": (520, 3300),
    "Klebsiella pneumoniae": (610, 3500),
}
YEAR_PEAK_BIN = 4500
SITES = ("A", "B", "C", "D")


def mz_to_bin(mz: float) -> int:
    """DRIAMS 6000-bin grid: 3 Da bins from m/z 2000 to 20000."""
    return int((mz - MZ_MIN) // BIN_WIDTH)


def bin_to_mz(b: int | np.ndarray) -> np.ndarray | float:
    """Lower edge (m/z) of a bin of the DRIAMS 6000-bin grid."""
    return MZ_MIN + BIN_WIDTH * np.asarray(b)


def synthetic_spectrum(
    rng: np.random.Generator, species: str, resistant: bool, year: int, shift: int = 0
) -> np.ndarray:
    """One fake binned spectrum (non-negative, roughly TIC-normalised scale)."""
    x = rng.gamma(1.0, 2e-5, N_BINS)
    for b in SPECIES_PEAKS[species]:
        x[b] += rng.normal(1e-3, 2e-4)
    if resistant:
        for b in RESISTANCE_PEAKS[species]:
            x[b] += max(0.0, rng.normal(6e-4, 3e-4))
    x[YEAR_PEAK_BIN] += 2e-4 * (year - 2014)
    if shift:
        x = np.roll(x, shift)
    return np.clip(x, 0, None).astype(np.float32)


def _write_spectrum(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"{i} {v:.6g}" for i, v in enumerate(values))
    path.write_text("bin_index binned_intensity\n" + body + "\n", encoding="utf-8")


def make_synthetic_driams(
    root: str | Path,
    n_patients: int = 40,
    years: tuple[int, ...] = (2015, 2016, 2017, 2018),
    n_external: int = 60,
    prevalence: float = 0.3,
    site_shift: int = 2,
    seed: int = 0,
) -> Path:
    """Write the fake DRIAMS tree under `root` and return it.

    `n_patients` per species and year at DRIAMS-A (1-2 spectra each; ~20% of patients
    come back the following year), `n_external` spectra per species at B, C and D.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    drugs = sorted({d for _, d in PAIRS})
    rows = []
    next_patient = {s: 0 for s, _ in PAIRS}
    returning: dict[str, list[tuple[int, bool]]] = {s: [] for s, _ in PAIRS}
    for year in years:
        for species, drug in PAIRS:
            patients = returning[species][: n_patients // 5]
            while len(patients) < n_patients:
                patients.append((next_patient[species], bool(rng.random() < prevalence)))
                next_patient[species] += 1
            returning[species] = patients[n_patients // 5 :]
            for num, res in patients:
                for _ in range(1 + int(rng.random() < 0.3)):
                    code = f"syn-{species[:2].lower()}-{year}-{len(rows):05d}"
                    _write_spectrum(
                        root / "DRIAMS-A" / "binned_6000" / str(year) / f"{code}.txt",
                        synthetic_spectrum(rng, species, res, year),
                    )
                    row = {"code": code, "species": species, "year": year}
                    row["patient_no"] = f"{num}_{year}_{species}"
                    row.update({d: ("R" if res else "S") if d == drug else "-" for d in drugs})
                    rows.append(row)
    a = pd.DataFrame(rows)
    for year in years:
        d = root / "DRIAMS-A" / "id" / str(year)
        d.mkdir(parents=True, exist_ok=True)
        a[a["year"] == year].drop(columns="year").to_csv(d / f"{year}_strat.csv", index=False)

    for site in SITES[1:]:
        ext = []
        for species, drug in PAIRS:
            for i in range(n_external):
                res = bool(rng.random() < prevalence)
                code = f"syn-{site.lower()}-{species[:2].lower()}-{i:04d}"
                _write_spectrum(
                    root / f"DRIAMS-{site}" / "binned_6000" / "2018" / f"{code}.txt",
                    synthetic_spectrum(rng, species, res, 2018, shift=site_shift),
                )
                row = {"code": code, "species": species}
                row.update({d: ("R" if res else "S") if d == drug else "-" for d in drugs})
                ext.append(row)
        d = root / f"DRIAMS-{site}" / "id" / "2018"
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(ext).to_csv(d / "2018_clean.csv", index=False)
    return root
