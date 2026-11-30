"""Shared three-channel batteries (GBF / facial / eye) — LOSO / direction / compactness.

Scope after the 2026-11-28 consolidation: only the three batteries that are
*unique* to the matched-grid channel view live here.  The 2-D separability battery
moved to ``experiments/separability.py`` (every convention in one table) and the
MMD battery to ``experiments/mmd.py`` (``--channels``), so each metric has exactly
one implementation.
 Every battery takes a window-level DataFrame with
subject_id / task_type / state + feature columns and returns plain dicts.

Estimator convention: linear SVM C=1 with training-fold z-score (the GBF main
pipeline口径), so the three channels are compared on equal footing. The frozen
main-line scripts (⑤⑨⑭) keep their own historical outputs untouched.

State coding: low focus = state in {fatigue, sleepy} (FatigueGuard vs eye CSV).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from analysis.normalize import zscore as standardize  # noqa: E402

LOW_STATES = {"fatigue", "sleepy"}

# channel -> (feature columns, 2-D ellipse pair)
CHANNELS = {
    "gbf": (["sigma", "iqr", "theta", "k"], ["sigma", "iqr"]),
    "facial": (["pc1", "pc2"], ["pc1", "pc2"]),
    "eye": (["mean_occ", "perclos_50", "blink_rate_ge100ms_per_min",
             "closure_dur_per_min_ge500ms_s"], ["mean_occ", "perclos_50"]),
}


def prepare(df: pd.DataFrame, cols: list[str], keep: set[str] | None) -> pd.DataFrame:
    d = df.copy()
    d["subject_id"] = d["subject_id"].astype(str).str.zfill(2)
    if keep is not None:
        d = d[d["subject_id"].isin(keep)]
    return d.dropna(subset=cols)


def _y(d: pd.DataFrame) -> np.ndarray:
    return d["state"].isin(LOW_STATES).to_numpy(int)


def loso_battery(d: pd.DataFrame, cols: list[str], seed: int = 42, n_boot: int = 2000) -> dict:
    """Discriminability: LOSO linear SVM, subject-level macro (primary) + pooled."""
    from analysis import focus_eval as fe

    if d["subject_id"].nunique() < 3 or len(d) < 20 or d["state"].nunique() < 2:
        return {}
    y = _y(d)
    yt, yp, ys, sc = fe.loso_predictions(d[cols].to_numpy(float), y,
                                         d["subject_id"].to_numpy(),
                                         seed=seed, with_scores=True)
    sm = fe.subject_level_metrics(yt, yp, ys, scores=sc)
    accs = np.array([v["accuracy"] for v in sm["per_subject"].values()])
    ci = fe.macro_bootstrap_ci(accs, n_boot=n_boot, seed=seed)
    return {"macro_acc": sm["subject_macro_accuracy"],
            "macro_ci_low": ci["ci_low"], "macro_ci_high": ci["ci_high"],
            "macro_auc": sm["subject_macro_auc"],
            "pooled_acc": float((yt == yp).mean()),
            "n_windows": int(len(d)), "n_subjects": sm["n_subjects"]}


def direction_battery(d: pd.DataFrame, cols: list[str]) -> dict:
    """H1 direction consistency per feature (subject x state medians, low - high).

    For the eye channel this is DESCRIPTIVE: n=19 was selected by the union gate
    on these indicators (circularity); evidential weight rests on LOSO/SR.
    """
    from scipy import stats as st

    low = "sleepy" if "sleepy" in set(d["state"]) else "fatigue"
    med = d.groupby(["subject_id", "state"])[cols].median()
    out = {}
    for c in cols:
        wide = med[c].unstack("state")
        if low not in wide.columns or "alert" not in wide.columns:
            continue
        delta = (wide[low] - wide["alert"]).dropna()
        if delta.size == 0:
            continue
        try:
            p = float(st.wilcoxon(delta, alternative="greater").pvalue) if (delta != 0).any() else float("nan")
        except ValueError:
            p = float("nan")
        sd = delta.std(ddof=1)
        out[c] = {"n_positive": int((delta > 0).sum()), "n_subjects": int(len(delta)),
                  "delta_median": float(delta.median()), "wilcoxon_p_greater": p,
                  "dz": float(delta.mean() / sd) if sd > 0 else float("nan"),
                  "zero_delta_frac": float((delta == 0).mean())}
    return out


def compactness_battery(d: pd.DataFrame, cols: list[str], seed: int = 42) -> dict:
    """Fisher ratio + silhouette + LOSO centroid assignment (z-scored windows)."""
    from analysis import focus_compactness as fc

    if d["subject_id"].nunique() < 3 or len(d) < 20 or d["state"].nunique() < 2:
        return {}
    X = standardize(d[cols].to_numpy(float))
    y = _y(d)
    ca = fc.loso_centroid_assignment(X, y, d["subject_id"].to_numpy())
    return {"fisher": float(fc.fisher_ratio(X, y)),
            "silhouette": float(fc.silhouette_state(X, y, seed=seed)),
            "loso_centroid_acc": float(ca.get("overall_accuracy", float("nan"))),
            "loso_centroid_margin": float(ca.get("mean_margin", float("nan")))}

