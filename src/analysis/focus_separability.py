"""Joint-separability pure functions for the GBF operator.

Reuses the generic confidence-ellipse / separation math in ``stats_tests`` (one
source of truth — no duplication) and packages it for the GBF-vs-negative-control
comparison. Given the high-focus and low-focus point clouds of ONE 2-D channel,
quantify how well the two states separate:

  * ``D_between`` — Euclidean distance between the two state centroids;
  * ``SR`` — separation ratio ``D_between / mean(R_high, R_low)`` (radius = mean
    distance of points to their own centroid); higher = more separated;
  * 95% confidence-ellipse overlap (Monte-Carlo) — lower = cleaner separation;
  * ``SR_perm_p`` — state-label permutation test on SR.

The GBF channel should separate (high SR, low overlap, small p) while the facial
negative control should not (SR near 0, ellipses largely overlapping) — the
modality/channel-specificity statement, now on the n=19 operator features.

The point clouds may be EITHER per-window points (distributional view; labels
permutation then affected by overlapping-window autocorrelation) OR per-subject
state means (primary unit for the cross-subject claim; strict permutation,
~19 points per state) — the caller chooses the unit. Values from the two units
are not comparable (aggregation shrinks the within-state radius).
"""

from __future__ import annotations

import numpy as np


def separation_summary(points_high: np.ndarray, points_low: np.ndarray,
                       level: float = 0.95, n_perm: int = 1000, seed: int = 42) -> dict:
    """Separation + 95% confidence-ellipse overlap for one 2-D channel."""
    from analysis import stats_tests as st

    hi = np.asarray(points_high, dtype=np.float64)
    lo = np.asarray(points_low, dtype=np.float64)
    if hi.ndim != 2 or lo.ndim != 2 or hi.shape[1] != 2 or lo.shape[1] != 2:
        raise ValueError("separation_summary expects two [n, 2] point clouds")
    hi = hi[np.isfinite(hi).all(axis=1)]
    lo = lo[np.isfinite(lo).all(axis=1)]
    if hi.shape[0] < 3 or lo.shape[0] < 3:
        return {"n_high": int(hi.shape[0]), "n_low": int(lo.shape[0]), "SR": float("nan"),
                "SR_perm_p": float("nan"), "ellipse_overlap_frac_of_min": float("nan"),
                "ellipse_overlapping": None, "ell_high": None, "ell_low": None}

    ell_hi = st.confidence_ellipse_params(hi, level)
    ell_lo = st.confidence_ellipse_params(lo, level)
    sep = st.separation_metrics(hi, lo)
    ov = st.ellipse_overlap_fraction(ell_hi, ell_lo, seed=seed)
    perm = st.permutation_test_sr(hi, lo, n_perm=n_perm, seed=seed)
    return {
        "n_high": int(hi.shape[0]),
        "n_low": int(lo.shape[0]),
        "D_between": float(sep["D_between"]),
        "R_high": float(sep["R_alert"]),
        "R_low": float(sep["R_fatigue"]),
        "SR": float(sep["SR"]),
        "SR_perm_p": float(perm["p_perm"]),
        "ellipse_overlap_frac_of_min": float(ov["overlap_frac_of_min_ellipse"]),
        "ellipse_overlap_jaccard": float(ov["overlap_jaccard"]),
        "ellipse_overlapping": bool(ov["overlapping"]),
        "area_high": float(ell_hi["area"]),
        "area_low": float(ell_lo["area"]),
        "ell_high": ell_hi,
        "ell_low": ell_lo,
    }
