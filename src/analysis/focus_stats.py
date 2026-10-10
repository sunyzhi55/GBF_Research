"""Statistics helpers for the 20260914 P0 nodes (§12.10, §12.12, §12.13).

Pure numpy/scipy/pandas with an OPTIONAL statsmodels dependency:

  * multiple-comparison corrections: Bonferroni, Sidak, Benjamini-Hochberg FDR;
  * random-intercept mixed model ``y ~ Condition + (1|Subject)`` via
    statsmodels MixedLM when available, otherwise the algebraically
    equivalent within-subject (fixed-effect) estimator — so the script
    always runs even on a server without statsmodels;
  * small OLS helper for the S4.12 self-anchoring regression.

The within-subject fallback returns the SAME point estimate as a
random-intercept mixed model's Condition coefficient for a balanced
design (the classic within/fixed-effect equivalence); its p-value uses
the within degrees of freedom (n_obs − n_subjects − n_fixed).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


# ──────────────────────────────────────────────────────────────────────
# Multiple-comparison corrections (§12.13)
# ──────────────────────────────────────────────────────────────────────


def bonferroni(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = np.isfinite(p).sum()
    out = np.where(np.isfinite(p), np.clip(p * n, 0, 1), np.nan)
    return out


def sidak(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = np.isfinite(p).sum()
    out = np.where(np.isfinite(p), 1.0 - np.power(1.0 - np.clip(p, 0, 1), n), np.nan)
    return out


def fdr_bh(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg step-up adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=np.float64)
    finite = np.isfinite(p)
    idx = np.where(finite)[0]
    if idx.size == 0:
        return np.full_like(p, np.nan)
    pv = p[idx]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * n / (np.arange(n) + 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.full(n, np.nan)
    out[order] = adj
    full = np.full_like(p, np.nan)
    full[idx] = out
    return full


CORRECTIONS = {"bonferroni": bonferroni, "sidak": sidak, "fdr_bh": fdr_bh}


def apply_correction(pvals, method: str = "bonferroni") -> np.ndarray:
    method = method.lower()
    if method not in CORRECTIONS:
        raise ValueError(f"unknown correction '{method}'; choose from {list(CORRECTIONS)}")
    return CORRECTIONS[method](pvals)


# ──────────────────────────────────────────────────────────────────────
# OLS helper (S4.12 regression)
# ──────────────────────────────────────────────────────────────────────


def ols(y: np.ndarray, X: np.ndarray, add_intercept: bool = True) -> dict:
    """Ordinary least squares. X is [n, p] design (without intercept).

    Returns beta (incl. intercept first if added), fitted, resid, and the
    coefficient standard errors / t / p for each term.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if add_intercept:
        X = np.column_stack([np.ones(len(y)), X])
    n, p = X.shape
    XtX = X.T @ X
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    dof = max(n - p, 1)
    sigma2 = float(resid @ resid) / dof
    try:
        cov = sigma2 * np.linalg.inv(XtX)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(p, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    pvals = np.array([2 * sps.t.sf(abs(tt), dof) if np.isfinite(tt) else np.nan for tt in t])
    return {"beta": beta, "se": se, "t": t, "p": pvals, "fitted": fitted,
            "resid": resid, "dof": int(dof), "n": int(n)}


def subject_level_moderation(delta: np.ndarray, moderator: np.ndarray) -> dict:
    """Subject-level test of whether ``moderator`` moderates the per-subject
    change ``delta`` — the CORRECT unit for individual-differences moderation.

    Both inputs are one value per subject (e.g. delta = per-subject Δσ_self,
    moderator = per-subject CV_stability). Testing moderation at the subject
    level avoids the window-level pseudo-replication that inflates the
    interaction p when a subject-level moderator is interacted with thousands
    of autocorrelated windows. For a balanced 2-condition within-subject
    design this slope is algebraically the between-subject interaction of a
    random-intercept model.
    """
    d = np.asarray(delta, dtype=np.float64)
    m = np.asarray(moderator, dtype=np.float64)
    mask = np.isfinite(d) & np.isfinite(m)
    d, m = d[mask], m[mask]
    if d.size < 4:
        return {"n": int(d.size), "beta": np.nan, "p": np.nan,
                "pearson_r": np.nan, "pearson_p": np.nan}
    fit = ols(d, m)  # adds intercept; beta[1]/p[1] = moderator slope
    r, rp = sps.pearsonr(m, d)
    return {"n": int(d.size), "beta": float(fit["beta"][1]), "p": float(fit["p"][1]),
            "pearson_r": float(r), "pearson_p": float(rp)}


# ──────────────────────────────────────────────────────────────────────
# Random-intercept mixed model with within-subject fallback (§12.10/§12.12)
# ──────────────────────────────────────────────────────────────────────


def _within_estimator(df: pd.DataFrame, ycol: str, condcol: str, subjcol: str) -> dict:
    """Fixed-effect (within-subject) estimate of the Condition coefficient.

    Equivalent to a random-intercept mixed model's fixed Condition effect
    for a balanced design: demean y and Condition within each subject, then
    regress the demeaned y on the demeaned Condition (no intercept).
    """
    d = df[[ycol, condcol, subjcol]].dropna()
    if d.empty:
        return {"beta": np.nan, "se": np.nan, "t": np.nan, "p": np.nan,
                "method": "within", "n_obs": 0, "n_subjects": 0}
    g = d.groupby(subjcol)
    y = d[ycol].to_numpy(dtype=np.float64)
    c = d[condcol].to_numpy(dtype=np.float64)
    y_c = y - g[ycol].transform("mean").to_numpy(dtype=np.float64)
    c_c = c - g[condcol].transform("mean").to_numpy(dtype=np.float64)
    n_subj = int(g.ngroups)
    denom = float(c_c @ c_c)
    if denom <= 0:
        return {"beta": np.nan, "se": np.nan, "t": np.nan, "p": np.nan,
                "method": "within", "n_obs": int(len(d)), "n_subjects": n_subj}
    beta = float(c_c @ y_c) / denom
    resid = y_c - beta * c_c
    dof = max(len(d) - n_subj - 1, 1)
    sigma2 = float(resid @ resid) / dof
    se = float(np.sqrt(sigma2 / denom)) if denom > 0 else float("nan")
    t = beta / se if se > 0 else float("nan")
    p = float(2 * sps.t.sf(abs(t), dof)) if np.isfinite(t) else float("nan")
    return {"beta": beta, "se": se, "t": t, "p": p, "dof": int(dof),
            "method": "within", "n_obs": int(len(d)), "n_subjects": n_subj}


def mixedlm_condition_effect(
    df: pd.DataFrame, ycol: str, condcol: str, subjcol: str = "subject_id"
) -> dict:
    """Random-intercept mixed model ``y ~ Condition + (1|Subject)``.

    Uses statsmodels MixedLM (REML) when importable; otherwise falls back
    to the algebraically equivalent within-subject estimator. The returned
    dict always carries ``method`` so the report can state which path ran.
    """
    try:
        import statsmodels.formula.api as smf
    except Exception:
        return _within_estimator(df, ycol, condcol, subjcol)
    d = df[[ycol, condcol, subjcol]].dropna()
    if d.empty or d[condcol].nunique() < 2 or d[subjcol].nunique() < 2:
        return _within_estimator(df, ycol, condcol, subjcol)
    try:
        model = smf.mixedlm(f"{ycol} ~ {condcol}", data=d, groups=d[subjcol])
        res = model.fit(reml=True, method="lbfgs", disp=False)
        beta = float(res.fe_params.get(condcol, np.nan))
        se = float(res.bse.get(condcol, np.nan))
        t = float(res.tvalues.get(condcol, np.nan))
        p = float(res.pvalues.get(condcol, np.nan))
        return {"beta": beta, "se": se, "t": t, "p": p, "method": "statsmodels_mixedlm",
                "n_obs": int(len(d)), "n_subjects": int(d[subjcol].nunique())}
    except Exception:
        return _within_estimator(df, ycol, condcol, subjcol)


def mixedlm_interaction(
    df: pd.DataFrame,
    ycol: str,
    moderator: str,
    condcol: str,
    subjcol: str = "subject_id",
) -> dict:
    """``y ~ moderator * Condition + (1|Subject)`` — returns the interaction term.

    The moderator is a subject-level covariate (e.g. CV_stability); the
    interaction tests whether the high→low focus change scales with it
    (S4.12 dual-pathway mechanism). Falls back to a within-subject
    interaction estimator when statsmodels is unavailable.
    """
    inter = f"{moderator}:{condcol}"
    try:
        import statsmodels.formula.api as smf

        d = df[[ycol, moderator, condcol, subjcol]].dropna()
        if d.empty or d[condcol].nunique() < 2:
            return _within_interaction(df, ycol, moderator, condcol, subjcol)
        model = smf.mixedlm(f"{ycol} ~ {moderator} * {condcol}", data=d, groups=d[subjcol])
        res = model.fit(reml=True, method="lbfgs", disp=False)
        def g(series, key):
            return float(series.get(key, np.nan))
        return {
            "term": inter,
            "beta_moderator": g(res.fe_params, moderator),
            "beta_condition": g(res.fe_params, condcol),
            "beta_interaction": g(res.fe_params, inter),
            "p_moderator": g(res.pvalues, moderator),
            "p_condition": g(res.pvalues, condcol),
            "p_interaction": g(res.pvalues, inter),
            "method": "statsmodels_mixedlm",
            "n_obs": int(len(d)), "n_subjects": int(d[subjcol].nunique()),
        }
    except Exception:
        return _within_interaction(df, ycol, moderator, condcol, subjcol)


def _within_interaction(df, ycol, moderator, condcol, subjcol) -> dict:
    """Within-subject Condition + cross-level interaction, between moderator.

    The moderator is a SUBJECT-LEVEL covariate (constant within subject), so
    it has no within-subject variance: demeaning it would zero it out. The
    correct fixed-effect treatment is

        y_c = beta_c * cond_c + beta_i * (mod_grandcentered * cond_c) + e_c

    where ``_c`` is within-subject demeaning. ``beta_c`` (Condition main
    effect) and ``beta_i`` (cross-level interaction) come from this within
    regression; the moderator main effect is a BETWEEN-subject effect,
    estimated by OLS of the subject-mean y on the subject-level moderator.
    """
    nan_out = {"term": f"{moderator}:{condcol}", "beta_moderator": np.nan,
               "beta_condition": np.nan, "beta_interaction": np.nan,
               "p_moderator": np.nan, "p_condition": np.nan, "p_interaction": np.nan,
               "method": "within", "n_obs": 0, "n_subjects": 0}
    d = df[[ycol, moderator, condcol, subjcol]].dropna()
    if d.empty:
        return nan_out
    g = d.groupby(subjcol)
    n_subj = int(g.ngroups)
    y = d[ycol].to_numpy(float)
    c = d[condcol].to_numpy(float)
    m = d[moderator].to_numpy(float)
    y_c = y - g[ycol].transform("mean").to_numpy(float)
    c_c = c - g[condcol].transform("mean").to_numpy(float)
    m_gc = m - m.mean()                       # grand-center, NOT within-subject
    inter_c = m_gc * c_c
    X = np.column_stack([c_c, inter_c])
    denom = X.T @ X
    if np.linalg.matrix_rank(X) < X.shape[1] or float(np.trace(denom)) <= 0:
        return nan_out
    beta, *_ = np.linalg.lstsq(X, y_c, rcond=None)
    resid = y_c - X @ beta
    dof = max(len(d) - n_subj - X.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    try:
        se = np.sqrt(np.clip(np.diag(sigma2 * np.linalg.inv(denom)), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(X.shape[1], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    p = np.array([2 * sps.t.sf(abs(tt), dof) if np.isfinite(tt) else np.nan for tt in t])

    # between-subject moderator main effect: OLS of subject-mean y on moderator
    subj_tbl = g.agg(y_mean=(ycol, "mean"), mod=(moderator, "first")).reset_index()
    bm = ols(subj_tbl["y_mean"].to_numpy(float), subj_tbl["mod"].to_numpy(float))
    beta_m = float(bm["beta"][1]) if bm["beta"].size > 1 else np.nan
    p_m = float(bm["p"][1]) if bm["p"].size > 1 else np.nan

    return {"term": f"{moderator}:{condcol}",
            "beta_moderator": beta_m, "beta_condition": float(beta[0]),
            "beta_interaction": float(beta[1]),
            "p_moderator": p_m, "p_condition": float(p[0]), "p_interaction": float(p[1]),
            "method": "within", "n_obs": int(len(d)), "n_subjects": n_subj}


# ──────────────────────────────────────────────────────────────────────
# Split-half reliability (§12.1)
# ──────────────────────────────────────────────────────────────────────


def split_half_reliability(values_a: np.ndarray, values_b: np.ndarray) -> dict:
    """Pearson + Spearman between two halves across the same units, plus the
    Spearman-Brown corrected split-half coefficient.

    ``values_a``/``values_b`` are paired per unit (e.g. per subject the
    metric computed on the first vs second half of every segment).
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 3:
        return {"n": int(a.size), "pearson_r": np.nan, "pearson_p": np.nan,
                "spearman_r": np.nan, "spearman_p": np.nan, "spearman_brown": np.nan}
    pr, pp = sps.pearsonr(a, b)
    sr, sp = sps.spearmanr(a, b)
    sb = 2 * pr / (1 + pr) if np.isfinite(pr) and (1 + pr) != 0 else np.nan
    return {"n": int(a.size), "pearson_r": float(pr), "pearson_p": float(pp),
            "spearman_r": float(sr), "spearman_p": float(sp), "spearman_brown": float(sb)}
