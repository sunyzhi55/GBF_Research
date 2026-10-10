"""Unit tests for focus_stats (multiple comparisons, mixed model, S4.12 OLS).

Run:  pytest tests/test_focus_stats.py -v   (no data / statsmodels required)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_stats as fs  # noqa: E402


# ── multiple comparisons ─────────────────────────────────────────────


def test_bonferroni_and_sidak_ordering():
    p = np.array([0.001, 0.01, 0.04, 0.2])
    bon = fs.bonferroni(p)
    sid = fs.sidak(p)
    assert bon[0] == pytest.approx(0.004)
    assert np.all(bon >= p)
    assert np.all(sid <= bon)  # Sidak is uniformly less conservative
    assert np.all(sid >= p)


def test_bonferroni_clips_to_one():
    p = np.array([0.5, 0.6, 0.7])
    assert np.all(fs.bonferroni(p) <= 1.0)


def test_fdr_bh_monotone_and_bounded():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    adj = fs.fdr_bh(p)
    finite = adj[np.isfinite(adj)]
    assert np.all(finite <= 1.0)
    # BH-adjusted p in sorted order is non-decreasing
    assert np.all(np.diff(finite[np.argsort(p)]) >= -1e-12)
    assert np.all(adj >= p - 1e-12)


def test_fdr_handles_nan():
    p = np.array([0.01, np.nan, 0.02])
    adj = fs.fdr_bh(p)
    assert not np.isfinite(adj[1])
    assert np.isfinite(adj[0]) and np.isfinite(adj[2])


def test_apply_correction_dispatch():
    p = np.array([0.01, 0.02])
    assert np.allclose(fs.apply_correction(p, "bonferroni"), fs.bonferroni(p))
    with pytest.raises(ValueError):
        fs.apply_correction(p, "nope")


# ── OLS ──────────────────────────────────────────────────────────────


def test_ols_recovers_linear_relation():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 200)
    y = 2.0 + 3.0 * x + rng.normal(0, 0.05, 200)
    out = fs.ols(y, x)
    assert out["beta"][0] == pytest.approx(2.0, abs=0.1)   # intercept
    assert out["beta"][1] == pytest.approx(3.0, abs=0.1)   # slope
    assert out["p"][1] < 1e-6


# ── mixed model / within fallback ────────────────────────────────────


def _make_panel(n_subj=20, effect=5.0, seed=0):
    """Balanced panel: y = subject intercept + effect*condition + noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subj):
        intercept = rng.normal(50, 10)
        for cond in (0, 1):
            for rep in range(8):
                rows.append({
                    "subject_id": f"{i+1:02d}",
                    "condition": cond,
                    "y": intercept + effect * cond + rng.normal(0, 2),
                })
    return pd.DataFrame(rows)


def test_mixedlm_detects_condition_effect():
    df = _make_panel(effect=6.0, seed=1)
    res = fs.mixedlm_condition_effect(df, "y", "condition", "subject_id")
    assert res["beta"] == pytest.approx(6.0, abs=1.0)
    assert res["p"] < 1e-3
    assert res["method"] in {"statsmodels_mixedlm", "within"}


def test_within_estimator_matches_effect_when_statsmodels_absent():
    df = _make_panel(effect=4.0, seed=2)
    res = fs._within_estimator(df, "y", "condition", "subject_id")
    assert res["beta"] == pytest.approx(4.0, abs=0.6)
    assert res["p"] < 1e-3
    assert res["method"] == "within"


def test_within_estimator_null_effect_not_significant():
    df = _make_panel(effect=0.0, seed=3)
    res = fs._within_estimator(df, "y", "condition", "subject_id")
    assert abs(res["beta"]) < 1.0
    assert res["p"] > 0.05


def test_mixedlm_interaction_detects_moderation():
    rng = np.random.default_rng(4)
    rows = []
    for i in range(20):
        mod = rng.normal(0, 1)            # subject-level moderator
        intercept = rng.normal(0, 1)
        for cond in (0, 1):
            for _ in range(6):
                # change scales with moderator -> significant interaction
                y = intercept + (2.0 + 3.0 * mod) * cond + rng.normal(0, 0.5)
                rows.append({"subject_id": f"{i+1:02d}", "condition": cond,
                             "mod": mod, "y": y})
    df = pd.DataFrame(rows)
    res = fs.mixedlm_interaction(df, "y", "mod", "condition", "subject_id")
    assert res["p_condition"] < 1e-3
    assert res["p_interaction"] < 0.05
    assert res["beta_interaction"] > 0


# ── split-half reliability ───────────────────────────────────────────


def test_split_half_reliability_high_for_consistent():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 1, 40)
    b = a + rng.normal(0, 0.1, 40)  # near-identical halves
    out = fs.split_half_reliability(a, b)
    assert out["pearson_r"] > 0.95
    assert out["spearman_brown"] > 0.95
    assert out["pearson_p"] < 1e-6


def test_split_half_reliability_low_for_independent():
    rng = np.random.default_rng(6)
    a = rng.normal(0, 1, 40)
    b = rng.normal(0, 1, 40)
    out = fs.split_half_reliability(a, b)
    assert abs(out["pearson_r"]) < 0.4
    assert out["pearson_p"] > 0.05


def test_split_half_reliability_handles_short():
    out = fs.split_half_reliability(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert not np.isfinite(out["pearson_r"])


# ── subject-level moderation (correct unit, avoids pseudo-replication) ──


def test_subject_level_moderation_detects_positive_moderation():
    rng = np.random.default_rng(7)
    mod = rng.normal(0, 1, 40)
    delta = 5.0 + 4.0 * mod + rng.normal(0, 0.5, 40)  # change grows with moderator
    out = fs.subject_level_moderation(delta, mod)
    assert out["n"] == 40
    assert out["beta"] > 0
    assert out["p"] < 1e-6
    assert out["pearson_r"] > 0.9
    # slope and correlation must agree in sign
    assert np.sign(out["beta"]) == np.sign(out["pearson_r"])


def test_subject_level_moderation_null_is_not_significant():
    rng = np.random.default_rng(8)
    mod = rng.normal(0, 1, 40)
    delta = rng.normal(10, 1, 40)  # change independent of moderator
    out = fs.subject_level_moderation(delta, mod)
    assert out["p"] > 0.05
    assert abs(out["pearson_r"]) < 0.4


def test_subject_level_moderation_handles_tiny_input():
    out = fs.subject_level_moderation(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert out["n"] == 3
    assert not np.isfinite(out["beta"]) and not np.isfinite(out["p"])
