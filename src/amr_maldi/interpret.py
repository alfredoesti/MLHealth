"""M6 interpretability analyses (all on development data unless stated otherwise).

1. Global importance over m/z: L1 logistic-regression coefficients and LightGBM
   TreeSHAP (mean |SHAP| on the validation fold, via LightGBM's native
   `pred_contrib`, the same TreeSHAP algorithm as the `shap` package). Agreement
   across CV folds and across methods (top-k overlap with an m/z tolerance).
2. Sanity check (Adebayo et al. 2018): the same pipeline on permuted labels (permuted
   at patient level). If its importance map looks like the real one, the map reflects
   the data/model, not resistance.
3. Known biology: the MRSA-associated PSM-mec peak at m/z ~2415. Rank of its bins in
   every importance map, and its univariate AUROC.
4. Stability under m/z shifts (mass-calibration errors): performance and per-spectrum
   SHAP explanations when the validation spectra are shifted by a few bins (3 Da each).
5. Shortcut test: can the year (development data) or the hospital (gated: reads the
   external test spectra, never their labels) be predicted from the spectrum?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from amr_maldi.metrics import evaluate
from amr_maldi.models import build_model

MZ_MIN, BIN_WIDTH = 2000.0, 3.0
PSM_MEC_MZ = 2415.0


def bin_to_mz(b) -> np.ndarray:
    """Centre (m/z) of a bin of the DRIAMS 6000-bin grid (3 Da bins from 2000 Da)."""
    return MZ_MIN + BIN_WIDTH * (np.asarray(b) + 0.5)


def mz_to_bin(mz: float) -> int:
    return int((mz - MZ_MIN) // BIN_WIDTH)


def l1_logreg_params(C: float) -> dict:
    """L1 logistic regression parameters valid across scikit-learn versions."""
    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    l1 = {"l1_ratio": 1.0} if (major, minor) >= (1, 8) else {"penalty": "l1"}
    return {"C": float(C), "solver": "liblinear", **l1}


# ------------------------------------------------------------ importance


def lr_coefficients(model) -> np.ndarray:
    """Coefficients (on standardised bins) of a fitted logreg pipeline."""
    return np.asarray(model[-1].coef_).ravel()


def lightgbm_shap(model, X: np.ndarray) -> np.ndarray:
    """Per-spectrum TreeSHAP values (n, n_bins) of a fitted LGBMClassifier (log-odds)."""
    contrib = model.booster_.predict(np.asarray(X), pred_contrib=True)
    return np.asarray(contrib)[:, :-1]  # last column is the expected value


def top_bins(importance: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k bins with the largest |importance| (ties broken by index)."""
    imp = np.abs(np.asarray(importance))
    return np.argsort(-imp, kind="stable")[:k]


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int, tolerance: int = 0) -> float:
    """Fraction of a's top-k bins that have one of b's top-k bins within `tolerance` bins."""
    ta, tb = top_bins(a, k), top_bins(b, k)
    if tolerance == 0:
        return len(set(ta) & set(tb)) / k
    return float(np.mean([np.min(np.abs(tb - t)) <= tolerance for t in ta]))


def importance_rank(importance: np.ndarray, bins) -> int:
    """Best (1-based) rank of any of `bins` in |importance|."""
    order = np.argsort(-np.abs(np.asarray(importance)), kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return int(ranks[np.asarray(bins)].min())


def permute_labels_by_group(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Permute labels at patient level (each patient keeps one label for all its spectra)."""
    y, groups = np.asarray(y), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    lab = np.array([y[groups == g].max() for g in uniq])
    return np.random.default_rng(seed).permutation(lab)[inv]


# ------------------------------------------------------------ peak 2415


def peak_report(
    X: np.ndarray, y: np.ndarray, mz: float = PSM_MEC_MZ, tolerance: int = 1
) -> dict[str, float]:
    """Univariate check of a peak: max intensity over bins mz +- tolerance bins."""
    b = mz_to_bin(mz)
    bins = np.arange(max(0, b - tolerance), min(X.shape[1], b + tolerance + 1))
    x = np.asarray(X)[:, bins].max(axis=1)
    y = np.asarray(y)
    return {
        "mz": mz,
        "bins": ",".join(map(str, bins)),
        "auroc_univariate": float(roc_auc_score(y, x)),
        "mean_intensity_R": float(x[y == 1].mean()),
        "mean_intensity_S": float(x[y == 0].mean()),
    }


# ------------------------------------------------------------ m/z shifts


def shift_spectra(X: np.ndarray, shift: int) -> np.ndarray:
    """Shift every spectrum by `shift` bins along m/z (zeros enter at the border)."""
    X = np.asarray(X)
    out = np.zeros_like(X)
    if shift > 0:
        out[:, shift:] = X[:, :-shift]
    elif shift < 0:
        out[:, :shift] = X[:, -shift:]
    else:
        out[:] = X
    return out


def shift_robustness(model, X: np.ndarray, y: np.ndarray, shifts) -> pd.DataFrame:
    """Metrics of a fitted model on validation spectra shifted by each number of bins."""
    rows = []
    for s in shifts:
        prob = model.predict_proba(shift_spectra(X, int(s)))[:, 1]
        rows.append({"shift_bins": int(s), "shift_da": BIN_WIDTH * int(s), **evaluate(y, prob)})
    return pd.DataFrame(rows)


def explanation_stability(model, X: np.ndarray, shifts) -> pd.DataFrame:
    """Local SHAP stability (LightGBM): mean cosine similarity between each spectrum's
    SHAP vector and that of its shifted version, aligned back to the original m/z.

    A shift-robust explanation follows the peaks: the SHAP vector of the shifted
    spectrum, shifted back, should resemble the original one."""
    base = lightgbm_shap(model, X)
    rows = []
    for s in shifts:
        sh = lightgbm_shap(model, shift_spectra(X, int(s)))
        aligned = shift_spectra(sh, -int(s))
        num = (base * aligned).sum(axis=1)
        den = np.linalg.norm(base, axis=1) * np.linalg.norm(aligned, axis=1) + 1e-12
        same = (base * sh).sum(axis=1) / (
            np.linalg.norm(base, axis=1) * np.linalg.norm(sh, axis=1) + 1e-12
        )
        rows.append(
            {
                "shift_bins": int(s),
                "cosine_aligned": float(np.mean(num / den)),
                "cosine_unaligned": float(np.mean(same)),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------ shortcuts


def shortcut_auroc(
    X: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    model_name: str = "logreg",
    params: dict | None = None,
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Patient-grouped CV AUROC for predicting a nuisance variable (year, site).

    Multi-class targets use macro one-vs-rest AUROC. ~0.5 = no shortcut available.
    """
    target, groups = np.asarray(target), np.asarray(groups)
    classes = np.unique(target)
    if len(classes) < 2:
        raise ValueError("Shortcut target needs at least two values")
    y = np.searchsorted(classes, target)
    prob = np.zeros((len(y), len(classes)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in sgkf.split(np.zeros(len(y)), y, groups):
        if len(classes) == 2:
            m = build_model(model_name, params, seed).fit(X[tr], y[tr])
            prob[va, 1] = m.predict_proba(X[va])[:, 1]
        else:
            for c in range(len(classes)):  # one-vs-rest, binary models only
                m = build_model(model_name, params, seed).fit(X[tr], (y[tr] == c).astype(int))
                prob[va, c] = m.predict_proba(X[va])[:, 1]
    if len(classes) == 2:
        auc = roc_auc_score(y, prob[:, 1])
    else:
        auc = float(np.mean([roc_auc_score(y == c, prob[:, c]) for c in range(len(classes))]))
    return {"n": len(y), "n_classes": len(classes), "auroc": float(auc)}
