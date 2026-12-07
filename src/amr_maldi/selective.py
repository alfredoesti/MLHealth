"""RQ-d (M5): selective prediction (abstention) on P(resistant).

Clinical reading: the MALDI-TOF spectrum is available ~24-48 h before the
antimicrobial susceptibility test (AST). The model may call an isolate
"susceptible" (p <= t_lo) or "resistant" (p >= t_hi) and abstain in between; the
abstained isolates simply wait for the AST. The question is how many patients get
an early call while the error rate among the calls stays below a fixed limit.

Errors are asymmetric:
  - false susceptible (resistant isolate called S, "very major error" in AST terms):
    the patient may receive an ineffective antibiotic -> strict limit;
  - false resistant (susceptible isolate called R): unnecessary broad-spectrum
    therapy -> looser limit.
Thresholds are chosen on one set of patients and evaluated on another.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def risk_coverage_curve(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Error of the thresholded prediction among the most confident isolates.

    Isolates are sorted by confidence |p - threshold|; row k keeps the k most
    confident. Columns: coverage (fraction kept), risk (misclassification rate among
    kept), n_kept.
    """
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    order = np.argsort(-np.abs(p - threshold), kind="stable")
    wrong = ((p[order] >= threshold).astype(int) != y[order]).astype(float)
    n_kept = np.arange(1, len(y) + 1)
    return pd.DataFrame(
        {"coverage": n_kept / len(y), "risk": np.cumsum(wrong) / n_kept, "n_kept": n_kept}
    )


def aurc(curve: pd.DataFrame) -> float:
    """Area under the risk-coverage curve (lower is better), mean risk over coverages."""
    return float(curve["risk"].mean())


def fit_abstention_thresholds(
    y: np.ndarray,
    p: np.ndarray,
    max_false_susceptible: float,
    max_false_resistant: float,
    min_calls: int = 10,
) -> tuple[float, float]:
    """Thresholds (t_lo, t_hi) with the largest coverage on (y, p) such that

      - among isolates with p <= t_lo, the fraction resistant <= max_false_susceptible;
      - among isolates with p >= t_hi, the fraction susceptible <= max_false_resistant;

    each side needing at least `min_calls` isolates (else that side never calls:
    t_lo = -inf or t_hi = +inf). Guarantees t_lo < t_hi.
    """
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    n = len(ps)
    k = np.arange(1, n + 1)
    # Low side: candidate t_lo = ps[i], keep only the last index of tied values.
    last_of_tie = np.r_[ps[1:] != ps[:-1], True]
    frac_r_low = np.cumsum(ys) / k
    ok_lo = last_of_tie & (frac_r_low <= max_false_susceptible) & (k >= min_calls)
    t_lo = float(ps[np.flatnonzero(ok_lo).max()]) if ok_lo.any() else -np.inf
    # High side: candidate t_hi = ps[i], counting isolates with p >= ps[i].
    first_of_tie = np.r_[True, ps[1:] != ps[:-1]]
    n_high = n - np.arange(n)
    frac_s_high = np.cumsum((1 - ys)[::-1])[::-1] / n_high
    ok_hi = first_of_tie & (frac_s_high <= max_false_resistant) & (n_high >= min_calls)
    ok_hi &= ps > t_lo
    t_hi = float(ps[np.flatnonzero(ok_hi).min()]) if ok_hi.any() else np.inf
    return t_lo, t_hi


def apply_abstention(
    y: np.ndarray, p: np.ndarray, t_lo: float, t_hi: float, groups: np.ndarray | None = None
) -> dict[str, float]:
    """Outcome of the policy on (y, p): coverage, calls and observed error rates."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    call_s, call_r = p <= t_lo, p >= t_hi
    decided = call_s | call_r
    n_s, n_r = int(call_s.sum()), int(call_r.sum())
    out = {
        "n": len(y),
        "coverage": float(decided.mean()),
        "n_called_S": n_s,
        "n_called_R": n_r,
        "false_susceptible_rate": float(y[call_s].mean()) if n_s else np.nan,
        "false_resistant_rate": float(1 - y[call_r].mean()) if n_r else np.nan,
        "error_among_calls": float((y[call_s].sum() + (1 - y[call_r]).sum()) / decided.sum())
        if decided.any()
        else np.nan,
        # share of truly resistant isolates flagged early (escalation gets earlier)
        "resistant_flagged_early": float(call_r[y == 1].mean()) if (y == 1).any() else np.nan,
    }
    if groups is not None:
        groups = np.asarray(groups)
        out["n_patients"] = int(len(np.unique(groups)))
        out["patients_with_early_call"] = int(len(np.unique(groups[decided])))
        out["patient_coverage"] = out["patients_with_early_call"] / out["n_patients"]
    return out


def thresholds_from_predictions(
    preds: pd.DataFrame,
    policies: list[dict],
    min_calls: int = 10,
    keys: tuple[str, ...] = ("species", "drug", "model"),
) -> pd.DataFrame:
    """Abstention thresholds per (pair, model, policy) fitted on ALL given predictions.

    Team decision (logbook Session 19): for the final evaluation the thresholds are chosen
    on the full development predictions (raw probabilities) and applied unchanged to the
    final test predictions, reporting the error actually obtained. The returned rows also
    carry the in-sample outcome on the development predictions.
    """
    rows = []
    for key, g in preds.groupby(list(keys), sort=True):
        y, p = g["y_true"].to_numpy(), g["y_prob"].to_numpy()
        for pol in policies:
            t_lo, t_hi = fit_abstention_thresholds(
                y, p, pol["max_false_susceptible"], pol["max_false_resistant"], min_calls
            )
            dev = apply_abstention(y, p, t_lo, t_hi)
            rows.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    **pol,
                    "t_lo": t_lo,
                    "t_hi": t_hi,
                    **{f"dev_{k}": v for k, v in dev.items()},
                }
            )
    return pd.DataFrame(rows)


def apply_thresholds(
    preds: pd.DataFrame,
    thresholds: pd.DataFrame,
    keys: tuple[str, ...] = ("species", "drug", "model"),
) -> pd.DataFrame:
    """Apply saved thresholds to new predictions, per eval_set (if present) and policy."""
    by = list(keys) + (["eval_set"] if "eval_set" in preds.columns else [])
    rows = []
    for key, g in preds.groupby(by, sort=True):
        meta = dict(zip(by, key, strict=True))
        sel = thresholds
        for k in keys:
            sel = sel[sel[k] == meta[k]]
        if sel.empty:
            raise KeyError(f"no abstention thresholds for {meta}")
        for _, t in sel.iterrows():
            out = apply_abstention(
                g["y_true"].to_numpy(), g["y_prob"].to_numpy(), t["t_lo"], t["t_hi"]
            )
            rows.append(
                {
                    **meta,
                    "max_false_susceptible": t["max_false_susceptible"],
                    "max_false_resistant": t["max_false_resistant"],
                    "t_lo": t["t_lo"],
                    "t_hi": t["t_hi"],
                    **out,
                }
            )
    return pd.DataFrame(rows)


def check_threshold_source(thresholds: pd.DataFrame, mode: str) -> None:
    """Refuse thresholds fitted for another final-evaluation mode.

    Thresholds for the temporal (2018) final must not come from holdout_train predictions,
    which contain 2018 DRIAMS-A labels; the `mode` column written by
    scripts/abstention_thresholds.py records the source.
    """
    if "mode" not in thresholds.columns:
        raise ValueError("thresholds file has no 'mode' column (regenerate it)")
    modes = set(thresholds["mode"])
    if modes != {mode}:
        raise ValueError(f"thresholds were fitted for mode(s) {sorted(modes)}, not '{mode}'")


def check_no_year(preds: pd.DataFrame, year: int) -> None:
    """Refuse development predictions that contain spectra from `year` or later."""
    if (preds["year"] >= year).any():
        raise ValueError(f"development predictions contain spectra from {year} or later")


def check_threshold_coverage(thresholds: pd.DataFrame, pairs: list[dict], models) -> None:
    """Refuse, before any test data is read, thresholds missing a (pair, model) of a config."""
    have = set(zip(thresholds["species"], thresholds["drug"], thresholds["model"], strict=True))
    missing = [
        (p["species"], p["drug"], m)
        for p in pairs
        for m in models
        if (p["species"], p["drug"], m) not in have
    ]
    if missing:
        raise KeyError(f"no abstention thresholds for {missing}")
