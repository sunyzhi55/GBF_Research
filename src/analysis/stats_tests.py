"""Core statistics for the Nature-submission verification experiments.

Implements the four-level statistical framework specified in the
supervisor's plan (实施方案 第三部分 / 核心实验方案.md / do-thing.md):

  Level 1 (H1, state-level difference)
      Paired Wilcoxon signed-rank + paired t-test + Cohen's d (d_z / d_av)
      + bootstrap CI + direction consistency + paired Hotelling's T^2.

  Level 2 (H2, within-state cross-individual compactness)
      Per-dimension CV, intra-class mean radius, window-shuffle
      permutation test (windows re-assigned to fake individuals).

  Level 3 (H1+H2 joint separation)
      Separation ratio SR = D_between / mean(R_A, R_F), 95% confidence
      ellipses, Monte-Carlo ellipse overlap, state-label permutation test.

  Level 4 (negative control) reuses the exact same functions on the
  facial-appearance channel.

All functions are pure numpy/scipy and fully seeded for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

# ──────────────────────────────────────────────────────────────────────
# Effect sizes
# ──────────────────────────────────────────────────────────────────────


def cohen_dz(diff: np.ndarray) -> float:
    """Cohen's d for paired designs: mean(diff) / sd(diff)."""
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if diff.size < 2:
        return float("nan")
    sd = diff.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(diff.mean() / sd)


def cohen_dav(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d using the average of the two group SDs (d_av)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        return float("nan")
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if pooled <= 0:
        return float("nan")
    return float((x.mean() - y.mean()) / pooled)


def bootstrap_ci_dz(
    diff: np.ndarray,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for paired Cohen's d_z (resample subjects)."""
    diff = np.asarray(diff, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample = diff[rng.integers(0, n, size=n)]
        sd = sample.std(ddof=1)
        stats[b] = sample.mean() / sd if sd > 0 else np.nan
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return (float("nan"), float("nan"))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.percentile(stats, [100 * alpha, 100 * (1 - alpha)])
    return (float(lo), float(hi))


# ──────────────────────────────────────────────────────────────────────
# Level 1 — H1: paired state-level tests
# ──────────────────────────────────────────────────────────────────────


@dataclass
class PairedTestResult:
    metric: str
    expected_direction: str  # "decrease" | "increase" | "none"
    n: int
    mean_alert: float
    mean_fatigue: float
    diff_mean: float  # fatigue - alert
    t_stat: float
    p_ttest: float
    w_stat: float
    p_wilcoxon: float  # two-sided
    p_wilcoxon_one_sided: float  # in the expected direction
    dz: float
    dz_ci: tuple[float, float]
    dav: float
    n_consistent: int  # subjects moving in the expected direction
    consistency: float  # n_consistent / n
    dz_aligned: float = float("nan")  # sign-aligned: positive = expected direction
    dz_aligned_ci: tuple[float, float] = (float("nan"), float("nan"))
    extra: dict = field(default_factory=dict)

    @property
    def direction_ok(self) -> bool:
        if self.expected_direction == "decrease":
            return self.diff_mean < 0
        if self.expected_direction == "increase":
            return self.diff_mean > 0
        return True

    def as_dict(self) -> dict:
        out = {
            "metric": self.metric,
            "expected_direction": self.expected_direction,
            "n": self.n,
            "mean_alert": self.mean_alert,
            "mean_fatigue": self.mean_fatigue,
            "diff_mean_fatigue_minus_alert": self.diff_mean,
            "t_stat": self.t_stat,
            "p_ttest": self.p_ttest,
            "wilcoxon_W": self.w_stat,
            "p_wilcoxon_two_sided": self.p_wilcoxon,
            "p_wilcoxon_one_sided_expected": self.p_wilcoxon_one_sided,
            "cohen_dz": self.dz,
            "dz_ci_low": self.dz_ci[0],
            "dz_ci_high": self.dz_ci[1],
            "cohen_dz_aligned": self.dz_aligned,
            "dz_aligned_ci_low": self.dz_aligned_ci[0],
            "dz_aligned_ci_high": self.dz_aligned_ci[1],
            "cohen_dav": self.dav,
            "n_consistent_direction": self.n_consistent,
            "direction_consistency": self.consistency,
        }
        for k, v in self.extra.items():
            out[k] = v
        return out


def paired_h1_tests(
    alert: np.ndarray,
    fatigue: np.ndarray,
    metric: str,
    expected_direction: str = "none",
    n_boot: int = 10_000,
    seed: int = 42,
) -> PairedTestResult:
    """Paired H1 tests on per-subject state means (alert vs fatigue).

    Parameters
    ----------
    alert, fatigue : arrays of per-subject values (same subjects, paired).
    expected_direction : "decrease" (k should drop in fatigue),
        "increase" (theta should rise), or "none" (two-sided only).
    """
    alert = np.asarray(alert, dtype=np.float64)
    fatigue = np.asarray(fatigue, dtype=np.float64)
    mask = np.isfinite(alert) & np.isfinite(fatigue)
    alert, fatigue = alert[mask], fatigue[mask]
    diff = fatigue - alert  # diff < 0 means decrease in fatigue

    n = diff.size
    t_stat, p_t = sps.ttest_rel(fatigue, alert)

    # Wilcoxon signed-rank: two-sided, plus one-sided in expected direction.
    zero_method = "wilcox"
    try:
        w_stat, p_w = sps.wilcoxon(fatigue, alert, zero_method=zero_method, alternative="two-sided")
    except ValueError:
        # all differences zero
        w_stat, p_w = float("nan"), 1.0
    if expected_direction == "decrease":
        alt = "less"  # fatigue < alert
    elif expected_direction == "increase":
        alt = "greater"
    else:
        alt = "two-sided"
    try:
        _, p_w1 = sps.wilcoxon(fatigue, alert, zero_method=zero_method, alternative=alt)
    except ValueError:
        p_w1 = 1.0

    if expected_direction == "decrease":
        n_consistent = int(np.sum(diff < 0))
    elif expected_direction == "increase":
        n_consistent = int(np.sum(diff > 0))
    else:
        n_consistent = int(np.sum(diff != 0))

    dz = cohen_dz(diff)
    ci = bootstrap_ci_dz(diff, n_boot=n_boot, seed=seed)

    # Sign-aligned effect size: positive = change in the expected direction
    # (e.g. d_z = 4.1 for a significant decrease when "decrease" is expected).
    if expected_direction == "decrease":
        sign = -1.0
    elif expected_direction == "increase":
        sign = 1.0
    else:
        sign = 0.0
    dz_aligned = dz * sign if sign else float("nan")
    ci_aligned = (
        tuple(sorted((ci[0] * sign, ci[1] * sign))) if sign else (float("nan"), float("nan"))
    )

    return PairedTestResult(
        metric=metric,
        expected_direction=expected_direction,
        n=int(n),
        mean_alert=float(np.mean(alert)),
        mean_fatigue=float(np.mean(fatigue)),
        diff_mean=float(np.mean(diff)),
        t_stat=float(t_stat),
        p_ttest=float(p_t),
        w_stat=float(w_stat),
        p_wilcoxon=float(p_w),
        p_wilcoxon_one_sided=float(p_w1),
        dz=dz,
        dz_ci=ci,
        dav=cohen_dav(fatigue, alert),
        n_consistent=n_consistent,
        consistency=n_consistent / n if n else float("nan"),
        dz_aligned=dz_aligned,
        dz_aligned_ci=ci_aligned,
    )


def hotelling_t2_paired(diff_matrix: np.ndarray) -> dict:
    """Paired multivariate test: one-sample Hotelling's T^2 on the
    per-subject difference vectors (fatigue - alert).

    T^2 = n * dbar' S^-1 dbar ;  F = (n - p) / (p * (n - 1)) * T^2 ~ F(p, n - p)
    """
    d = np.asarray(diff_matrix, dtype=np.float64)
    d = d[np.isfinite(d).all(axis=1)]
    n, p = d.shape
    if n < 3:
        return {"n": int(n), "T2": float("nan"), "F": float("nan"), "p": float("nan"), "df1": p, "df2": 0}
    dbar = d.mean(axis=0)
    S = np.cov(d, rowvar=False, ddof=1)
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        S_inv = np.linalg.pinv(S)
    t2 = float(n * dbar @ S_inv @ dbar)
    df1, df2 = p, n - p
    f_stat = (df2 / (df1 * (n - 1))) * t2
    p_val = float(sps.f.sf(f_stat, df1, df2))
    return {"n": int(n), "T2": t2, "F": float(f_stat), "p": p_val, "df1": int(df1), "df2": int(df2)}


# ──────────────────────────────────────────────────────────────────────
# Level 2 — H2: within-state compactness
# ──────────────────────────────────────────────────────────────────────


@dataclass
class ClusterMetrics:
    n: int
    centroid: np.ndarray
    cv_per_dim: np.ndarray  # std/mean per dimension (ddof=1)
    mean_radius: float  # mean Euclidean distance to centroid
    radius_std: float
    radius_cv: float  # radius_std / mean_radius
    radius_over_centroid: float  # mean_radius / ||centroid||

    def as_dict(self, prefix: str) -> dict:
        return {
            f"{prefix}_n": self.n,
            f"{prefix}_centroid_k": float(self.centroid[0]),
            f"{prefix}_centroid_theta": float(self.centroid[1]),
            f"{prefix}_cv_dim1": float(self.cv_per_dim[0]),
            f"{prefix}_cv_dim2": float(self.cv_per_dim[1]),
            f"{prefix}_mean_radius": self.mean_radius,
            f"{prefix}_radius_std": self.radius_std,
            f"{prefix}_radius_cv": self.radius_cv,
            f"{prefix}_radius_over_centroid": self.radius_over_centroid,
        }


def cluster_metrics(points: np.ndarray) -> ClusterMetrics:
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    centroid = pts.mean(axis=0)
    radii = np.linalg.norm(pts - centroid, axis=1)
    mean_r = float(radii.mean()) if radii.size else float("nan")
    std_r = float(radii.std(ddof=1)) if radii.size > 1 else float("nan")
    cv_dims = []
    for j in range(pts.shape[1]):
        col = pts[:, j]
        m = abs(col.mean())
        s = col.std(ddof=1)
        # CV undefined/meaningless for zero-centred coordinates (e.g. PCA
        # scores): |mean| negligible relative to the spread
        cv_dims.append(s / m if m > 1e-12 and m > 0.05 * s else float("nan"))
    cent_norm = float(np.linalg.norm(centroid))
    return ClusterMetrics(
        n=int(pts.shape[0]),
        centroid=centroid,
        cv_per_dim=np.asarray(cv_dims, dtype=np.float64),
        mean_radius=mean_r,
        radius_std=std_r,
        radius_cv=std_r / mean_r if mean_r and np.isfinite(mean_r) and mean_r > 0 else float("nan"),
        radius_over_centroid=mean_r / cent_norm if cent_norm > 0 else float("nan"),
    )


# ──────────────────────────────────────────────────────────────────────
# Level 3 — joint separation: SR, confidence ellipses, permutation
# ──────────────────────────────────────────────────────────────────────


def separation_metrics(points_a: np.ndarray, points_f: np.ndarray) -> dict:
    """SR = ||mu_A - mu_F|| / mean(R_A, R_F) (实施方案 3.4 / 核心实验方案 步骤三)."""
    a = np.asarray(points_a, dtype=np.float64)
    f = np.asarray(points_f, dtype=np.float64)
    a = a[np.isfinite(a).all(axis=1)]
    f = f[np.isfinite(f).all(axis=1)]
    mu_a, mu_f = a.mean(axis=0), f.mean(axis=0)
    d_between = float(np.linalg.norm(mu_a - mu_f))
    r_a = float(np.linalg.norm(a - mu_a, axis=1).mean())
    r_f = float(np.linalg.norm(f - mu_f, axis=1).mean())
    denom = 0.5 * (r_a + r_f)
    sr = d_between / denom if denom > 0 else float("nan")
    return {
        "D_between": d_between,
        "R_alert": r_a,
        "R_fatigue": r_f,
        "SR": sr,
    }


def permutation_test_sr(
    points_a: np.ndarray,
    points_f: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
) -> dict:
    """Permute state labels across the pooled subject-state points and
    recompute SR; p = fraction of permuted SR >= observed SR
    ((1 + count) / (1 + n_perm) corrected)."""
    a = np.asarray(points_a, dtype=np.float64)
    f = np.asarray(points_f, dtype=np.float64)
    a = a[np.isfinite(a).all(axis=1)]
    f = f[np.isfinite(f).all(axis=1)]
    pooled = np.concatenate([a, f], axis=0)
    n_a = a.shape[0]
    sr_obs = separation_metrics(a, f)["SR"]

    rng = np.random.default_rng(seed)
    n = pooled.shape[0]
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        pa, pf = pooled[perm[:n_a]], pooled[perm[n_a:]]
        sr_p = separation_metrics(pa, pf)["SR"]
        if np.isfinite(sr_p) and sr_p >= sr_obs:
            count += 1
    p_val = (1.0 + count) / (1.0 + n_perm)
    return {"SR_observed": sr_obs, "n_perm": n_perm, "p_perm": p_val}


def confidence_ellipse_params(points: np.ndarray, level: float = 0.95) -> dict:
    """Gaussian 95% data ellipse: {(x) : (x-mu)' S^-1 (x-mu) <= chi2_p}.

    Returns matplotlib-ready parameters: centre, angle (deg), width, height
    (width/height are FULL axes lengths = 2 * sqrt(chi2 * eigenvalue)).
    """
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    mu = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False, ddof=1)
    chi2 = float(sps.chi2.ppf(level, df=2))
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending order; largest eigenvalue last
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * np.sqrt(chi2 * eigvals[0])
    height = 2.0 * np.sqrt(chi2 * eigvals[1])
    return {
        "mu": mu,
        "cov": cov,
        "chi2": chi2,
        "angle": angle,
        "width": float(width),
        "height": float(height),
        "area": float(np.pi * width * height / 4.0),
    }


def ellipse_overlap_fraction(
    ell_a: dict,
    ell_f: dict,
    grid_n: int = 900,
    seed: int = 42,
) -> dict:
    """Monte-Carlo estimate of the area overlap between two ellipses.

    Returns fractions relative to each ellipse area and a boolean
    ``overlapping`` (overlap > 0.5% of the smaller ellipse).
    """
    mus = [ell_a["mu"], ell_f["mu"]]
    widths = [ell_a["width"], ell_f["width"]]
    heights = [ell_a["height"], ell_f["height"]]
    angles = [ell_a["angle"], ell_f["angle"]]

    lo_x = min(m[0] - w / 2 for m, w in zip(mus, widths))
    hi_x = max(m[0] + w / 2 for m, w in zip(mus, widths))
    lo_y = min(m[1] - h / 2 for m, h in zip(mus, heights))
    hi_y = max(m[1] + h / 2 for m, h in zip(mus, heights))

    rng = np.random.default_rng(seed)
    xs = rng.uniform(lo_x, hi_x, size=grid_n)
    ys = rng.uniform(lo_y, hi_y, size=grid_n)
    pts = np.stack([xs, ys], axis=1)

    inside = []
    for mu, w, h, ang in zip(mus, widths, heights, angles):
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        rot = np.array([[c, s], [-s, c]])
        rel = (pts - mu) @ rot.T
        norm = (rel[:, 0] / (w / 2)) ** 2 + (rel[:, 1] / (h / 2)) ** 2
        inside.append(norm <= 1.0)
    inside_a, inside_f = inside
    box_area = (hi_x - lo_x) * (hi_y - lo_y)
    area_a = ell_a["area"]
    area_f = ell_f["area"]
    frac_a = float(inside_a.mean() * box_area / area_a) if area_a > 0 else float("nan")
    frac_f = float(inside_f.mean() * box_area / area_f) if area_f > 0 else float("nan")
    overlap_area = float((inside_a & inside_f).mean() * box_area)
    frac_overlap_min = overlap_area / min(area_a, area_f) if min(area_a, area_f) > 0 else float("nan")
    frac_overlap_min = float(min(frac_overlap_min, 1.0)) if np.isfinite(frac_overlap_min) else frac_overlap_min
    union_area = area_a + area_f - overlap_area
    frac_jaccard = overlap_area / union_area if union_area > 0 else float("nan")
    return {
        "overlap_area": overlap_area,
        "overlap_frac_of_alert_ellipse": frac_a,
        "overlap_frac_of_fatigue_ellipse": frac_f,
        "overlap_frac_of_min_ellipse": frac_overlap_min,
        "overlap_jaccard": frac_jaccard,
        "overlapping": bool(frac_overlap_min > 0.005),
    }


# ──────────────────────────────────────────────────────────────────────
# Convenience: supplementary compactness + Level-3 evaluation of one channel
# ──────────────────────────────────────────────────────────────────────


def evaluate_channel(
    points_a: np.ndarray,
    points_f: np.ndarray,
    n_perm: int = 1000,
    ellipse_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Supplementary compactness (CV / radii) and joint separation (SR,
    ellipses, permutation) for one 2-D channel of per-subject points.

    In plan v3 these are DESCRIPTIVE metrics (可区分性, reported alongside
    the delta-theta framework), not pass/fail gates.
    """
    res: dict = {}
    m_a = cluster_metrics(points_a)
    m_f = cluster_metrics(points_f)
    res.update(m_a.as_dict("alert"))
    res.update(m_f.as_dict("fatigue"))
    sep = separation_metrics(points_a, points_f)
    res.update(sep)
    perm = permutation_test_sr(points_a, points_f, n_perm=n_perm, seed=seed)
    res["SR_perm_p"] = perm["p_perm"]
    ell_a = confidence_ellipse_params(points_a, level=ellipse_level)
    ell_f = confidence_ellipse_params(points_f, level=ellipse_level)
    ov = ellipse_overlap_fraction(ell_a, ell_f, seed=seed)
    res["ellipse_overlap_frac_of_min"] = ov["overlap_frac_of_min_ellipse"]
    res["ellipse_overlapping"] = ov["overlapping"]
    return res
