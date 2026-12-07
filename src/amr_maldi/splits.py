"""Patient-level splits. The only sanctioned way to split data in this project."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

_PATIENT_BASE_RE = r"^(\d+)_"


def patient_base(patient_no: pd.Series | np.ndarray | list) -> np.ndarray:
    """Return the numeric patient base of DRIAMS-A `patient_no` values.

    `patient_no` has the form '{num}_{year}_{species}', so the same person seen in
    two years gets two different strings. Grouping by the numeric base keeps every
    spectrum of that person in a single partition across years (no cross-year
    leakage). Values that do not match '{num}_...' are returned unchanged.
    The function is meant to be applied within one species (one pair at a time).
    """
    s = pd.Series(np.asarray(patient_no, dtype=object)).astype(str)
    base = s.str.extract(_PATIENT_BASE_RE, expand=False)
    return base.fillna(s).to_numpy(dtype=object)


def group_kfold(
    groups: pd.Series | np.ndarray, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic K-fold where every patient/isolate code lands in a single fold."""
    groups = np.asarray(groups)
    dummy = np.zeros(len(groups))
    return [(tr, va) for tr, va in GroupKFold(n_splits=n_splits).split(dummy, groups=groups)]


def temporal_split(
    years: pd.Series | np.ndarray, groups: pd.Series | np.ndarray, test_year: int
) -> tuple[np.ndarray, np.ndarray]:
    """Train on years < test_year, test on test_year.

    Patients that appear in both periods are dropped from train so none is shared.
    """
    years = np.asarray(years)
    groups = np.asarray(groups)
    test_mask = years == test_year
    test_groups = set(groups[test_mask])
    train_mask = (years < test_year) & ~np.isin(groups, list(test_groups))
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask)


def assert_no_group_overlap(
    groups: pd.Series | np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray
) -> None:
    """Raise if any patient/isolate appears in both index sets."""
    groups = np.asarray(groups)
    shared = set(groups[idx_a]) & set(groups[idx_b])
    if shared:
        raise AssertionError(f"{len(shared)} groups appear in both sets (data leakage)")


# ---------------------------------------------------------------------------
# New split functions (added in feat/m1-frozen-splits)
# ---------------------------------------------------------------------------


def stratified_group_holdout(
    groups: pd.Series | np.ndarray,
    labels: pd.Series | np.ndarray,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold-out test split at the group level, stratified by majority label per group.

    Groups are assigned to train or test as a whole (no group appears in both).
    Stratification uses the majority label (0 or 1) of each group.

    Returns:
        (train_idx, test_idx) — integer positions into the input arrays.
    """
    groups = np.asarray(groups)
    labels = np.asarray(labels, dtype=float)

    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)

    group_label: dict = {}
    for g in unique_groups:
        mask = groups == g
        vals = labels[mask]
        valid = vals[~np.isnan(vals)]
        group_label[g] = int(np.round(np.mean(valid))) if len(valid) > 0 else 0

    pos_groups = [g for g in unique_groups if group_label[g] == 1]
    neg_groups = [g for g in unique_groups if group_label[g] == 0]

    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    n_test_pos = max(1, round(len(pos_groups) * test_size))
    n_test_neg = max(1, round(len(neg_groups) * test_size))

    test_groups = set(pos_groups[:n_test_pos]) | set(neg_groups[:n_test_neg])
    test_mask = np.isin(groups, list(test_groups))
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def group_cv_on_train(
    groups: pd.Series | np.ndarray,
    train_idx: np.ndarray,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """K-fold CV on the training portion, grouped by patient.

    Returns list of (fold_train_idx, fold_val_idx) as GLOBAL integer positions
    (i.e. valid indices into the original full arrays, not into train_idx).
    """
    groups = np.asarray(groups)
    sub_groups = groups[train_idx]
    dummy = np.zeros(len(train_idx))
    return [
        (train_idx[local_tr], train_idx[local_va])
        for local_tr, local_va in GroupKFold(n_splits=n_splits).split(dummy, groups=sub_groups)
    ]


def stratified_group_cv_on_train(
    groups: pd.Series | np.ndarray,
    labels: pd.Series | np.ndarray,
    train_idx: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Seeded StratifiedGroupKFold on the training portion.

    Like `group_cv_on_train` (every group in exactly one validation fold, GLOBAL
    integer positions returned), but folds also keep a similar proportion of
    resistant spectra, and the assignment is shuffled with a fixed seed.
    """
    groups = np.asarray(groups)
    labels = np.asarray(labels, dtype=float)
    train_idx = np.asarray(train_idx)
    sub_labels = labels[train_idx]
    if np.isnan(sub_labels).any():
        raise ValueError("Training labels must not contain NaN")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy = np.zeros(len(train_idx))
    return [
        (train_idx[local_tr], train_idx[local_va])
        for local_tr, local_va in sgkf.split(
            dummy, sub_labels.astype(int), groups=groups[train_idx]
        )
    ]


def hospital_split(
    sites: pd.Series | np.ndarray,
    labels: pd.Series | np.ndarray,
    source_site: str,
    target_site: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, test_idx) for a cross-hospital split.

    Train = rows whose site column equals source_site.
    Test  = rows whose site column equals target_site.

    No patient overlap is assumed across hospitals (different institutions).
    This function is implemented and tested but no split files are generated
    for DRIAMS-B/C/D because those datasets are not yet downloaded.

    Args:
        sites: array of site labels aligned with the dataset (one per spectrum).
        labels: not used here; kept for API symmetry with other split functions.
        source_site: site value for training (e.g. 'A').
        target_site: site value for testing (e.g. 'B').
    """
    sites = np.asarray(sites)
    return np.flatnonzero(sites == source_site), np.flatnonzero(sites == target_site)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def save_splits(
    split_dict: dict,
    output_dir: str | Path,
    metadata: dict,
) -> Path:
    """Save split indices as CSVs + metadata.json with SHA-256 hashes.

    split_dict keys:
        'holdout_train':  np.ndarray of integer positions
        'holdout_test':   np.ndarray of integer positions
        'cv_folds':       list of (train_idx, val_idx) tuples
        'temporal_train': np.ndarray
        'temporal_test':  np.ndarray
        'codes':          array of spectrum UUIDs (aligned with the full dataset)
        'groups':         array of patient group keys (numeric patient base)
        'labels':         array of float labels (0/1/NaN)
        'years':          array of acquisition years

    metadata: dict of run-level info (seed, label_rules, group_def, ...).
              sha256, generated_date, and partition stats are added automatically.

    Returns the path to metadata.json.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    codes = np.asarray(split_dict["codes"])
    groups = np.asarray(split_dict["groups"])
    labels = np.asarray(split_dict["labels"], dtype=float)
    years = np.asarray(split_dict["years"])

    def _write_csv(name: str, idx: np.ndarray, *, include_labels: bool = True) -> str:
        row: dict = {"code": codes[idx], "group": groups[idx], "year": years[idx]}
        if include_labels:
            row["label"] = labels[idx]
        df = pd.DataFrame(row)
        path = out / name
        # Force LF so hashes are identical on every OS (see .gitattributes).
        df.to_csv(path, index=False, lineterminator="\n")
        return _sha256(path)

    sha: dict[str, str] = {}
    sha["holdout_train.csv"] = _write_csv("holdout_train.csv", split_dict["holdout_train"])
    # Test CSVs: labels are intentionally omitted to prevent accidental use before final evaluation.
    sha["holdout_test.csv"] = _write_csv(
        "holdout_test.csv", split_dict["holdout_test"], include_labels=False
    )

    for fold_i, (tr_idx, va_idx) in enumerate(split_dict["cv_folds"]):
        sha[f"cv_fold{fold_i}_train.csv"] = _write_csv(f"cv_fold{fold_i}_train.csv", tr_idx)
        sha[f"cv_fold{fold_i}_val.csv"] = _write_csv(f"cv_fold{fold_i}_val.csv", va_idx)

    sha["temporal_train.csv"] = _write_csv("temporal_train.csv", split_dict["temporal_train"])
    # Test CSVs: labels intentionally omitted.
    sha["temporal_test.csv"] = _write_csv(
        "temporal_test.csv", split_dict["temporal_test"], include_labels=False
    )

    def _part_stats(idx: np.ndarray) -> dict:
        lbl = labels[idx]
        valid = lbl[~np.isnan(lbl)]
        return {
            "n_spectra": int(len(idx)),
            "n_patients": int(len(np.unique(groups[idx]))),
            "n_positive": int((valid == 1).sum()),
            "n_negative": int((valid == 0).sum()),
            "prevalence": float(valid.mean()) if len(valid) > 0 else float("nan"),
        }

    meta = {
        **metadata,
        "generated_date": str(date.today()),
        "sha256": sha,
        "partitions": {
            "holdout_train": _part_stats(split_dict["holdout_train"]),
            "cv_folds": [
                {"fold": i, "train": _part_stats(tr), "val": _part_stats(va)}
                for i, (tr, va) in enumerate(split_dict["cv_folds"])
            ],
            "temporal_train": _part_stats(split_dict["temporal_train"]),
        },
    }

    meta_path = out / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", newline="\n")
    return meta_path


def load_splits(split_dir: str | Path) -> dict:
    """Load splits saved by save_splits. Verifies SHA-256 hashes.

    Returns a dict with DataFrames for each partition.
    Raises ValueError if any hash mismatches (file tampered or regenerated).
    """
    d = Path(split_dir)
    meta = json.loads((d / "metadata.json").read_text())

    for fname, expected in meta["sha256"].items():
        actual = _sha256(d / fname)
        if actual != expected:
            raise ValueError(
                f"Hash mismatch for {fname}: "
                f"expected {expected[:12]}..., got {actual[:12]}... "
                "The split file may have been modified after generation."
            )

    def _read(name: str) -> pd.DataFrame:
        return pd.read_csv(d / name)

    cv_folds = []
    fold_i = 0
    while (d / f"cv_fold{fold_i}_train.csv").exists():
        cv_folds.append((_read(f"cv_fold{fold_i}_train.csv"), _read(f"cv_fold{fold_i}_val.csv")))
        fold_i += 1

    return {
        "holdout_train": _read("holdout_train.csv"),
        "holdout_test": _read("holdout_test.csv"),
        "cv_folds": cv_folds,
        "temporal_train": _read("temporal_train.csv"),
        "temporal_test": _read("temporal_test.csv"),
        "metadata": meta,
    }
