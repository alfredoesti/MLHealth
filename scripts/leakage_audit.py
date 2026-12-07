"""Leakage audit on the holdout_train CV folds (development data only; logbook Session 23).

Usage:
    python scripts/leakage_audit.py

Checks per pair and fold: patient-group and code overlap (must be empty), exact duplicate
spectra, nearest-neighbour cosine similarity between validation and training spectra, 1-NN
label agreement, and, as a reference, the similarity of spectra of the same patient vs random
pairs of different patients. Model inputs are the 6000 binned intensities only.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from amr_maldi.data import (
    SPLITS_DIR,
    load_binned_spectra,
    load_cv_folds,
    load_partition,
    pair_dirname,
)
from amr_maldi.run import fold_indices

PAIRS = [
    ("Staphylococcus aureus", "Oxacillin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
]


def audit_pair(species: str, drug: str, seed: int = 0) -> None:
    pdir = SPLITS_DIR / pair_dirname(species, drug)
    tr = load_partition(pdir, "holdout_train")
    folds = fold_indices(tr["code"], load_cv_folds(pdir))
    X = load_binned_spectra(tr["code"], tr["year"], "A")
    y = tr["label"].astype(int).to_numpy()
    g = tr["group"].astype(str).to_numpy()
    codes = tr["code"].astype(str).to_numpy()
    print(f"\n=== {species} / {drug}: n={len(tr)} patients={len(set(g))}")
    print("duplicate codes:", int(tr["code"].duplicated().sum()))
    h = np.array([hashlib.md5(r.tobytes()).hexdigest() for r in X])
    print("spectra with an exact duplicate vector:", int(pd.Series(h).duplicated(keep=False).sum()))
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    rows = []
    for i, (a, b) in enumerate(folds):
        if set(g[a]) & set(g[b]) or set(codes[a]) & set(codes[b]):
            raise AssertionError(f"fold {i}: patient or code overlap between train and validation")
        sim = Xn[b] @ Xn[a].T  # validation x train cosine similarity
        nn, j = sim.max(1), sim.argmax(1)
        rows.append(
            {
                "fold": i,
                "exact_duplicates": len(set(h[a]) & set(h[b])),
                "nn_cos_median": np.median(nn),
                "nn_cos_p99": np.quantile(nn, 0.99),
                "frac_nn_ge_0.99": (nn >= 0.99).mean(),
                "frac_nn_ge_0.999": (nn >= 0.999).mean(),
                "nn1_label_agreement": (y[a][j] == y[b]).mean(),
                "majority_rate": max(y[b].mean(), 1 - y[b].mean()),
            }
        )
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    same = []
    for idx in pd.Series(range(len(g))).groupby(g).indices.values():
        if len(idx) > 1:
            s = Xn[idx] @ Xn[idx].T
            same += list(s[np.triu_indices(len(idx), 1)])
    rng = np.random.default_rng(seed)
    ia, ib = rng.integers(0, len(g), 20000), rng.integers(0, len(g), 20000)
    keep = g[ia] != g[ib]
    diff = (Xn[ia[keep]] * Xn[ib[keep]]).sum(1)
    print(
        f"cosine, same patient: n={len(same)} median={np.median(same):.4f} "
        f"p90={np.quantile(same, 0.9):.4f} | different patients: median={np.median(diff):.4f} "
        f"p99={np.quantile(diff, 0.99):.4f} p99.9={np.quantile(diff, 0.999):.4f}"
    )


if __name__ == "__main__":
    for species, drug in PAIRS:
        audit_pair(species, drug)
