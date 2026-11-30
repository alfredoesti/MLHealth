"""Load development partitions and binned spectra.

Only train/validation partitions can be loaded here. The frozen test CSVs
(`holdout_test.csv`, `temporal_test.csv`) are reserved for the final evaluation
script and are refused on purpose (see CONTRIBUTING.md).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from amr_maldi.paths import site_dir

N_BINS = 6000
REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "processed" / "spectra_cache"


def pair_dirname(species: str, drug: str) -> str:
    """Directory name of a species/drug pair inside data/splits/."""
    return f"{species.replace(' ', '_')}_{drug.replace(' ', '_')}"


def load_partition(pair_dir: str | Path, name: str) -> pd.DataFrame:
    """Load a development partition (e.g. 'cv_fold0_train', 'temporal_train').

    Raises PermissionError for any test partition: those may only be read by the
    final evaluation script.
    """
    if "test" in name:
        raise PermissionError(
            f"Refusing to load '{name}': test partitions are reserved for the final evaluation."
        )
    df = pd.read_csv(Path(pair_dir) / f"{name}.csv")
    if "label" not in df.columns or df["label"].isna().any():
        raise ValueError(f"Partition '{name}' must have a complete 'label' column.")
    return df


def load_cv_folds(pair_dir: str | Path) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Return the (train, val) DataFrames of every CV fold stored for a pair."""
    pair_dir = Path(pair_dir)
    n_folds = len(list(pair_dir.glob("cv_fold*_train.csv")))
    if n_folds == 0:
        raise FileNotFoundError(f"No CV folds found in {pair_dir}")
    return [
        (load_partition(pair_dir, f"cv_fold{i}_train"), load_partition(pair_dir, f"cv_fold{i}_val"))
        for i in range(n_folds)
    ]


def binned_spectrum_path(code: str, year: int | str, site: str = "A") -> Path:
    """Path of one binned spectrum: {site_dir}/binned_6000/{year}/{code}.txt."""
    return site_dir(site) / "binned_6000" / str(year) / f"{code}.txt"


def read_binned_spectrum(path: str | Path) -> np.ndarray:
    """Read a DRIAMS binned spectrum file ('bin_index binned_intensity' per line)."""
    df = pd.read_csv(path, sep=" ")
    values = df["binned_intensity"].to_numpy(dtype=np.float32)
    if values.shape != (N_BINS,):
        raise ValueError(f"{path}: expected {N_BINS} bins, got {values.shape[0]}")
    return values


def load_binned_spectra(
    codes: pd.Series | list[str],
    years: pd.Series | list[int],
    site: str = "A",
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> np.ndarray:
    """Return an (n, 6000) float32 matrix of binned spectra in the order given.

    Results are cached as .npy (keyed by site, codes and years) under `cache_dir`,
    which is git-ignored. Pass cache_dir=None to disable caching. The key does not
    include file contents: if the DRIAMS files change, delete the cache directory.
    """
    codes = [str(c) for c in codes]
    years = [int(y) for y in years]
    if len(codes) != len(years):
        raise ValueError("codes and years must have the same length")

    cache_path = None
    if cache_dir is not None:
        key = hashlib.sha256(
            (site + "|" + ",".join(f"{c}:{y}" for c, y in zip(codes, years, strict=True))).encode()
        ).hexdigest()[:20]
        cache_path = Path(cache_dir) / f"{site}_{key}.npy"
        if cache_path.exists():
            return np.load(cache_path)

    X = np.empty((len(codes), N_BINS), dtype=np.float32)
    for i, (code, year) in enumerate(zip(codes, years, strict=True)):
        X[i] = read_binned_spectrum(binned_spectrum_path(code, year, site))

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, X)
    return X
