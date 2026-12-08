"""Main m/z regions of a global importance map (Task 4, M6).

From `importance.csv` written by `interpret_run` (normalised |importance| per bin, mean
and std over CV folds, real and permuted labels), take the top-k bins of one method,
merge bins closer than `tolerance` bins into regions, and describe each region:
importance under real vs permuted labels, fold-to-fold signal-to-noise, and whether the
other method also puts a top-k bin in it (consensus). Marking a region is a hypothesis
to check with domain knowledge, not a biological identification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BIN_DA = 3.0  # DRIAMS 6000-bin grid, m/z 2000-20000


def merge_bins(bins: np.ndarray, tolerance: int = 2) -> list[np.ndarray]:
    """Group sorted bin indices into runs where consecutive bins differ by <= tolerance+1."""
    b = np.sort(np.unique(np.asarray(bins, dtype=int)))
    if b.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(b) > tolerance + 1) + 1
    return np.split(b, cuts)


def top_regions(imp: pd.DataFrame, method: str, k: int = 20, tolerance: int = 2) -> pd.DataFrame:
    """Regions formed by the top-k bins of `method` (real labels) for ONE species/drug pair.

    `imp` holds the rows of a single pair with columns method, permuted_labels, bin, mz,
    importance_mean, importance_std. Regions are ranked by summed real importance.
    """
    if imp[["species", "drug"]].drop_duplicates().shape[0] != 1:
        raise ValueError("top_regions expects the rows of a single species/drug pair")
    real = imp[(imp["method"] == method) & (~imp["permuted_labels"])].set_index("bin")
    perm = imp[(imp["method"] == method) & (imp["permuted_labels"])].set_index("bin")
    if real.empty or perm.empty:
        raise ValueError(f"No real/permuted rows for method '{method}'")
    top = real["importance_mean"].sort_values(ascending=False, kind="stable").index[:k]
    rows = []
    for region in merge_bins(top.to_numpy(), tolerance):
        span = np.arange(region.min(), region.max() + 1)
        r = real.loc[span]
        peak_bin = int(r["importance_mean"].idxmax())
        mean, std = real.loc[peak_bin, "importance_mean"], real.loc[peak_bin, "importance_std"]
        rows.append(
            {
                "species": imp["species"].iloc[0],
                "drug": imp["drug"].iloc[0],
                "method": method,
                "bin_start": int(span.min()),
                "bin_end": int(span.max()),
                "mz_start": float(real.loc[span.min(), "mz"]),
                "mz_end": float(real.loc[span.max(), "mz"] + BIN_DA),
                "peak_bin": peak_bin,
                "peak_mz": float(real.loc[peak_bin, "mz"]),
                "n_top_bins": int(region.size),
                "importance_real": float(r["importance_mean"].sum()),
                "importance_permuted": float(perm.loc[span, "importance_mean"].sum()),
                "peak_snr": float(mean / std) if std > 0 else float("inf"),
            }
        )
    out = pd.DataFrame(rows).sort_values("importance_real", ascending=False, ignore_index=True)
    perm_sum = out["importance_permuted"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        # inf: the region has importance only under real labels (e.g. L1 zeroes it when permuted)
        out["ratio_real_vs_permuted"] = np.where(
            perm_sum > 0, out["importance_real"].to_numpy() / perm_sum, np.inf
        )
    out.insert(3, "region_rank", np.arange(1, len(out) + 1))
    return out


def add_consensus(
    regions: pd.DataFrame, other_top_bins: np.ndarray, tolerance: int = 2
) -> pd.DataFrame:
    """Flag regions that contain (within +-tolerance bins) a top-k bin of the other method."""
    other = np.asarray(other_top_bins, dtype=int)
    hit = [
        bool(np.any((other >= s - tolerance) & (other <= e + tolerance)))
        for s, e in zip(regions["bin_start"], regions["bin_end"], strict=True)
    ]
    return regions.assign(consensus_other_method=hit)


def main_regions(imp: pd.DataFrame, k: int = 20, tolerance: int = 2) -> pd.DataFrame:
    """Top regions of every method and pair in an importance table, with consensus flags."""
    out = []
    for _, d in imp.groupby(["species", "drug"], sort=True):
        methods = sorted(d["method"].unique())
        tops = {}
        for m in methods:
            real = d[(d["method"] == m) & (~d["permuted_labels"])]
            tops[m] = real.sort_values("importance_mean", ascending=False, kind="stable")[
                "bin"
            ].to_numpy()[:k]
        for m in methods:
            others = np.concatenate([tops[o] for o in methods if o != m] or [np.array([], int)])
            out.append(add_consensus(top_regions(d, m, k, tolerance), others, tolerance))
    return pd.concat(out, ignore_index=True)


def region_auroc(X: np.ndarray, target: np.ndarray, bin_start: int, bin_end: int) -> float:
    """Univariate AUROC of the summed intensity of bins [bin_start, bin_end] for `target`.

    0.5 = no signal; values below 0.5 mean lower intensity in the positive class.
    Returns NaN if `target` has a single class.
    """
    from sklearn.metrics import roc_auc_score

    target = np.asarray(target).astype(int)
    if np.unique(target).size < 2:
        return float("nan")
    return float(roc_auc_score(target, np.asarray(X)[:, bin_start : bin_end + 1].sum(axis=1)))


def region_reading(auroc_hospital_hygiene: float, auroc_resistance_clinical: float) -> str:
    """Hand-set descriptive reading of a region (thresholds not tuned; in-sample AUROCs).

    hh = |AUROC_HH - 0.5| (screening vs other spectra), clin = |AUROC_R/S clinical - 0.5|:
    "tracks screening (HospitalHygiene)" if hh >= 0.2 and clin < 0.05; "mixed (screening and
    clinical R/S)" if hh >= 0.2 and clin >= 0.05; "R/S signal in clinical spectra" if
    hh < 0.2 and clin >= 0.05; otherwise "unclear".
    """
    hh = abs(auroc_hospital_hygiene - 0.5)
    clin = abs(auroc_resistance_clinical - 0.5)
    if hh >= 0.2:
        return (
            "mixed (screening and clinical R/S)"
            if clin >= 0.05
            else "tracks screening (HospitalHygiene)"
        )
    return "R/S signal in clinical spectra" if clin >= 0.05 else "unclear"
