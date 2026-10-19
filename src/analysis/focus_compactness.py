"""Feature-compactness pure functions (supervisor plan 20260920, step 2 / T2).

"特征紧致性" = within the SAME state, features from different subjects /
segments / difficulties cluster tightly; the two states form two compact,
well-separated clusters; a NEW subject's windows fall near the correct
cluster. This is the missing half of the core claim (discriminability +
compactness).

All functions take an already-standardised feature matrix X [n, d], integer
state labels y (0 = high-focus/alert, 1 = low-focus/fatigue) and, where
needed, a subject id array. Pure numpy/scipy/sklearn, fully seeded.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def class_centroids(X: np.ndarray, y: np.ndarray) -> dict:
    return {int(c): X[y == c].mean(axis=0) for c in np.unique(y)}


def within_class_scatter(X: np.ndarray, y: np.ndarray) -> float:
    """Mean squared Euclidean distance of windows to their own state centroid."""
    cent = class_centroids(X, y)
    parts = [((X[y == c] - cent[c]) ** 2).sum(axis=1) for c in cent if (y == c).any()]
    if not parts:
        return float("nan")
    return float(np.mean(np.concatenate(parts)))


def between_class_distance(X: np.ndarray, y: np.ndarray) -> float:
    """Euclidean distance between the two state centroids."""
    cent = class_centroids(X, y)
    cs = list(cent.values())
    if len(cs) < 2:
        return float("nan")
    return float(np.linalg.norm(cs[0] - cs[1]))


def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Between-class distance^2 / within-class scatter (higher = tighter+separated)."""
    w = within_class_scatter(X, y)
    b = between_class_distance(X, y)
    if not np.isfinite(w) or not np.isfinite(b) or w <= EPS:
        return float("nan")
    return float(b ** 2 / w)


def silhouette_state(X: np.ndarray, y: np.ndarray, sample_size: int = 5000, seed: int = 42) -> float:
    from sklearn.metrics import silhouette_score

    if len(np.unique(y)) < 2 or X.shape[0] < 4:
        return float("nan")
    n = min(sample_size, X.shape[0])
    return float(silhouette_score(X, y, sample_size=n, random_state=seed))


def loso_centroid_assignment(X: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> dict:
    """Cross-subject compactness: assign each held-out subject's windows to the
    nearest state centroid built from the OTHER subjects.

    Returns overall accuracy, per-subject accuracy, and the mean margin
    (distance to wrong centroid − distance to correct centroid; >0 = correct).
    """
    subjects = np.asarray(subjects)
    uniq = sorted(set(subjects.tolist()))
    all_true, all_pred = [], []
    per_subject = {}
    margins = []
    for s in uniq:
        tr = subjects != s
        te = subjects == s
        if te.sum() == 0 or tr.sum() == 0:
            continue
        cent = class_centroids(X[tr], y[tr])
        if len(cent) < 2:
            continue
        classes = sorted(cent)
        D = np.stack([np.linalg.norm(X[te] - cent[c], axis=1) for c in classes], axis=1)
        pred = np.array(classes)[D.argmin(axis=1)]
        yt = y[te]
        acc = float((pred == yt).mean())
        per_subject[str(s)] = acc
        all_true.extend(yt.tolist())
        all_pred.extend(pred.tolist())
        # margin: distance to the wrong centroid minus to the correct one
        di = np.arange(D.shape[0])
        correct_d = D[di, [classes.index(int(t)) for t in yt]]
        wrong_d = D.max(axis=1)
        margins.extend((wrong_d - correct_d).tolist())
    all_true = np.asarray(all_true)
    all_pred = np.asarray(all_pred)
    return {
        "overall_accuracy": float((all_true == all_pred).mean()) if all_true.size else float("nan"),
        "n_windows": int(all_true.size),
        "n_subjects": len(per_subject),
        "mean_margin": float(np.mean(margins)) if margins else float("nan"),
        "per_subject_accuracy": per_subject,
    }


def compactness_vs_random(X: np.ndarray, y: np.ndarray, n_perm: int = 1000, seed: int = 42,
                          statistic: str = "fisher") -> dict:
    """Permutation test: is the observed separation tighter than random labels?

    Shuffles the state labels and recomputes the statistic; p = fraction of
    permuted values >= observed (one-tailed, higher = more separated).

    UNIT CAVEAT: windows are permuted independently, which pseudo-replicates —
    windows nest inside subjects and share a baseline. Use this as the window-level
    (descriptive) p; ``compactness_vs_subject_swap`` is the inferential one.
    """
    fn = {"fisher": fisher_ratio, "silhouette": lambda a, b: silhouette_state(a, b, seed=seed)}[statistic]
    obs = fn(X, y)
    if not np.isfinite(obs):
        return {"statistic": statistic, "observed": float("nan"), "p_one_tailed": float("nan"), "n_perm": 0}
    rng = np.random.default_rng(seed)
    count = 0
    n = y.size
    for _ in range(n_perm):
        yp = rng.permutation(y)
        v = fn(X, yp)
        if np.isfinite(v) and v >= obs:
            count += 1
    return {"statistic": statistic, "observed": float(obs),
            "p_one_tailed": float((1 + count) / (1 + n_perm)), "n_perm": int(n_perm)}


def compactness_vs_subject_swap(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                                n_perm: int = 1000, seed: int = 42) -> dict:
    """Subject-level permutation for the compactness claim (the inferential p).

    For each permutation, every subject's WHOLE state labelling is swapped
    (high↔low) or left intact with probability 1/2 — the paired-design sign-flip
    test. This keeps each subject's window counts, within-subject time structure
    and individual baseline, and destroys only the state contrast, so the null is
    generated at the unit of inference (subject) instead of at the window.

    Fisher ratio only: silhouette needs an O(n^2) distance matrix per permutation
    (n = thousands of windows), which is not affordable for 1000 permutations.
    Expects binary labels (0/1).
    """
    obs = fisher_ratio(X, y)
    if not np.isfinite(obs):
        return {"statistic": "fisher", "observed": float("nan"), "p_one_tailed": float("nan"),
                "n_perm": 0, "unit": "subject"}
    subjects = np.asarray(subjects)
    idx = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        yp = y.copy()
        for ii in idx:
            if ii.size and rng.random() < 0.5:
                yp[ii] = 1 - yp[ii]
        v = fisher_ratio(X, yp)
        if np.isfinite(v) and v >= obs:
            count += 1
    return {"statistic": "fisher", "observed": float(obs),
            "p_one_tailed": float((1 + count) / (1 + n_perm)), "n_perm": int(n_perm),
            "unit": "subject", "n_subjects": len(idx)}


def compactness_summary(X: np.ndarray, y: np.ndarray, subjects: np.ndarray | None = None,
                        n_perm: int = 1000, seed: int = 42) -> dict:
    """One-stop compactness report for a feature matrix."""
    out = {
        "n_windows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "within_class_scatter": within_class_scatter(X, y),
        "between_class_distance": between_class_distance(X, y),
        "fisher_ratio": fisher_ratio(X, y),
        "silhouette_state": silhouette_state(X, y, seed=seed),
    }
    fr = compactness_vs_random(X, y, n_perm=n_perm, seed=seed, statistic="fisher")
    out["fisher_p_vs_random"] = fr["p_one_tailed"]
    if subjects is not None:
        sw = compactness_vs_subject_swap(X, y, subjects, n_perm=n_perm, seed=seed)
        out["fisher_p_subject_swap"] = sw["p_one_tailed"]
        out["n_perm_subjects"] = sw["n_subjects"]
        lo = loso_centroid_assignment(X, y, subjects)
        out["loso_centroid_accuracy"] = lo["overall_accuracy"]
        out["loso_mean_margin"] = lo["mean_margin"]
        out["loso_per_subject_accuracy"] = lo["per_subject_accuracy"]
    return out
