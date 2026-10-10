"""MMD (Maximum Mean Discrepancy) pure functions for the GBF operator.

Distributional complement to the geometric compactness metrics in
``focus_compactness``. This module merges the three legacy ``*_MMD.py`` scripts
(``ADF_intra_inter_group_MMD`` / ``ADF_invariance_quantification_MMD`` /
``GAIPAT_intra_group_MMD``, now archived under ``legacy/``) into the operator
framework, so the same distributional evidence is reported on the n=19 GBF
feature table for both FatigueGuard and GAIPAT.

Two per-subject perspectives (RBF kernel, fixed median-heuristic bandwidth):

  * **intra-group MMD** — one subject's windows vs the SAME-state,
    leave-one-out group baseline. LOW => the representation is cross-subject
    invariant within a state, i.e. **compactness**.
  * **inter-group MMD** — one subject's windows vs the OPPOSITE-state pooled
    group. HIGH => the two states are distributionally separable, i.e.
    **discriminability**.
  * **separability ratio** = inter / intra. >1 means the representation puts a
    subject closer to its own state's group than to the opposite state.

All functions take an already-standardised feature matrix ``X`` [n, d], integer
state labels ``y`` (0 = high-focus/alert, 1 = low-focus/fatigue) and a
subject-id array. The bandwidth is computed once from ``X`` so MMD values are
comparable across subjects and across feature representations. Pure
numpy/scipy, deterministic.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def median_bandwidth(X: np.ndarray, max_points: int = 2000, seed: int = 42) -> float:
    """Median-heuristic RBF bandwidth = median pairwise Euclidean distance.

    Subsamples to ``max_points`` for large inputs; falls back to 1.0 when the
    median is degenerate (identical points).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] < 2:
        return 1.0
    if X.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        X = X[rng.choice(X.shape[0], size=max_points, replace=False)]
    from scipy.spatial.distance import pdist

    d = pdist(X)
    med = float(np.median(d)) if d.size else 0.0
    return med if med > 0 else 1.0


def rbf_kernel(P: np.ndarray, Q: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel matrix exp(-||p-q||^2 / (2 sigma^2)).

    Uses the Gram identity ||p-q||^2 = ||p||^2 + ||q||^2 - 2 p.q so memory is
    O(n_p * n_q) rather than O(n_p * n_q * d) — essential when the baseline pool
    (opposite-state windows) is large.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    pp = np.einsum("ij,ij->i", P, P)[:, None]
    qq = np.einsum("ij,ij->i", Q, Q)[None, :]
    d2 = pp + qq - 2.0 * (P @ Q.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-d2 / (2.0 * float(sigma) ** 2))


def mmd_rbf(P: np.ndarray, Q: np.ndarray, sigma: float) -> float:
    """Biased MMD estimate with an RBF kernel, returned as sqrt(MMD^2) >= 0.

    ``mmd_rbf(P, P, sigma) == 0`` exactly (biased estimator), which makes it a
    clean unit-test invariant.
    """
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape[0] < 1 or Q.shape[0] < 1:
        return 0.0
    K_pp = rbf_kernel(P, P, sigma)
    K_qq = rbf_kernel(Q, Q, sigma)
    K_pq = rbf_kernel(P, Q, sigma)
    m, n = P.shape[0], Q.shape[0]
    mmd2 = K_pp.sum() / (m * m) + K_qq.sum() / (n * n) - 2.0 * K_pq.sum() / (m * n)
    return float(np.sqrt(max(mmd2, 0.0)))


def per_subject_mmd(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                    sigma: float | None = None, seed: int = 42,
                    max_pool: int = 2000) -> list[dict]:
    """Per-subject intra/inter-group MMD for every state the subject has.

    For subject ``s`` in state ``c``:
      intra = MMD( windows(s, c) , windows(other subjects, c) )   # leave-one-out
      inter = MMD( windows(s, c) , windows(all subjects, not c) ) # opposite pool
      separability = inter / (intra + EPS)

    Baseline pools larger than ``max_pool`` are subsampled (seeded) to bound
    compute; MMD is stable at a few thousand points. Rows with <2 windows, or
    with a degenerate baseline, are skipped.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    subjects = np.asarray(subjects)
    if sigma is None:
        sigma = median_bandwidth(X, seed=seed)
    states = sorted(set(y.tolist()))
    if len(states) < 2:
        return []
    rng = np.random.default_rng(seed)

    def _cap(mat: np.ndarray) -> np.ndarray:
        if max_pool and mat.shape[0] > max_pool:
            return mat[rng.choice(mat.shape[0], size=max_pool, replace=False)]
        return mat

    rows: list[dict] = []
    for s in sorted(set(subjects.tolist())):
        for c in states:
            P = X[(subjects == s) & (y == c)]
            if P.shape[0] < 2:
                continue
            same_other = _cap(X[(subjects != s) & (y == c)])
            opposite = _cap(X[y != c])
            if same_other.shape[0] < 2 or opposite.shape[0] < 2:
                continue
            intra = mmd_rbf(P, same_other, sigma)
            inter = mmd_rbf(P, opposite, sigma)
            rows.append({
                "subject_id": str(s),
                "state": int(c),
                "n_windows": int(P.shape[0]),
                "intra_mmd": intra,
                "inter_mmd": inter,
                "separability": float(inter / (intra + EPS)),
            })
    return rows


def summarize_mmd(rows: list[dict]) -> dict:
    """Per-state mean +/- std of intra/inter/separability + paired intra-vs-inter.

    The paired tests ask whether inter > intra (states separable beyond
    within-state cross-subject spread). Returns ``{state: {...}}``.
    """
    if not rows:
        return {}
    from scipy.stats import ttest_rel, wilcoxon

    out: dict[int, dict] = {}
    for c in sorted({int(r["state"]) for r in rows}):
        intra = np.array([r["intra_mmd"] for r in rows if int(r["state"]) == c], dtype=float)
        inter = np.array([r["inter_mmd"] for r in rows if int(r["state"]) == c], dtype=float)
        sep = np.array([r["separability"] for r in rows if int(r["state"]) == c], dtype=float)
        ddof = 1 if intra.size > 1 else 0
        rec = {
            "n_subjects": int(intra.size),
            "intra_mean": float(intra.mean()),
            "intra_std": float(intra.std(ddof=ddof)),
            "inter_mean": float(inter.mean()),
            "inter_std": float(inter.std(ddof=ddof)),
            "sep_mean": float(sep.mean()),
            "sep_std": float(sep.std(ddof=ddof)),
            "inter_gt_intra_frac": float((inter > intra).mean()),
        }
        if intra.size >= 3:
            try:
                rec["wilcoxon_p"] = float(wilcoxon(intra, inter).pvalue)
            except Exception:
                rec["wilcoxon_p"] = float("nan")
            try:
                t = ttest_rel(intra, inter)
                rec["ttest_t"] = float(t.statistic)
                rec["ttest_p"] = float(t.pvalue)
            except Exception:
                rec["ttest_t"] = float("nan")
                rec["ttest_p"] = float("nan")
        out[int(c)] = rec
    return out
