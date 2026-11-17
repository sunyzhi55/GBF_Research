"""Unit tests for the per-window no-eye-closure sensitivity (focus_closure).

Run:  pytest tests/test_focus_closure.py -v   (no data / GPU needed)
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

from analysis import focus_closure as fc  # noqa: E402


# ── eye_occlusion ────────────────────────────────────────────────────


def test_eye_occlusion_flags_closed_frames():
    n = 200
    ear = np.full(n, 0.45)          # open
    ear[50:70] = 0.05               # closure block
    ear[120:125] = 0.10
    occ, closed, ear_ref = fc.eye_occlusion(ear, ear.copy(), [20.0, 20.0], [40.0, 40.0])
    assert ear_ref == pytest.approx(0.5)
    assert occ.min() >= 0.0 and occ.max() <= 1.0
    assert closed[50:70].all() and closed[120:125].all()   # occ >= 0.5
    assert not closed[:50].any() and not closed[70:120].any()


def test_eye_occlusion_uses_mean_of_both_eyes():
    ear_r = np.full(50, 0.45); ear_l = np.full(50, 0.25)   # mean 0.35
    occ, closed, ear_ref = fc.eye_occlusion(ear_r, ear_l, [20.0, 20.0], [40.0, 40.0])
    assert ear_ref == pytest.approx(0.5)
    assert occ[0] == pytest.approx(1 - 0.35 / 0.5)


# ── select_offset ────────────────────────────────────────────────────


def test_select_offset_recovers_true_offset():
    Ld = 400
    closed_full = np.zeros(Ld + 1, dtype=bool)
    closed_full[100:110] = True
    closed_full[300:310] = True
    drift = np.full(Ld, 10.0)
    # spikes sit where offset=1 aligns the closure block onto the drift grid
    drift[99:109] = 1000.0
    drift[299:309] = 1000.0
    off, sep = fc.select_offset([(drift, closed_full)])
    assert off == 1
    assert sep[1] > sep[0]


# ── window_closure_rows ──────────────────────────────────────────────


def test_window_closure_rows_closure_free_matches_allframe():
    rng = np.random.default_rng(0)
    drift = rng.gamma(3.0, 10.0, 200)
    closed = np.zeros(200, dtype=bool)
    rows = fc.window_closure_rows(drift, closed, 0, "01", "easy", "alert", window=64, stride=32)
    assert rows
    for r in rows:
        assert r["closure_frac"] == 0.0 and r["no_closure_window"] and r["low_closure_window"]
        assert r["sigma_openframe"] == pytest.approx(r["sigma_allframe"])


def test_window_closure_rows_openframe_excludes_closure_spikes():
    rng = np.random.default_rng(1)
    drift = rng.gamma(3.0, 10.0, 200)
    closed = np.zeros(200, dtype=bool)
    closed[10:40] = True                     # closure block
    drift[10:40] += 500.0                    # closures make the gaze estimate jump
    rows = fc.window_closure_rows(drift, closed, 0, "01", "easy", "fatigue", window=64, stride=32)
    hit = [r for r in rows if r["window_start"] <= 10 < r["window_start"] + 64]
    assert hit
    r = hit[0]
    assert r["closure_frac"] > 0 and not r["no_closure_window"]
    # open-frame sigma must be far below the all-frame sigma (spikes excluded)
    assert r["sigma_openframe"] < r["sigma_allframe"]


# ── per_subject_delta / group_permutation_p ──────────────────────────


def _win(subjects, hi_mu, lo_mu, seed=2, n_win=40):
    rng = np.random.default_rng(seed)
    rows = []
    for s in subjects:
        for state, mu in (("alert", hi_mu), ("fatigue", lo_mu)):
            for i in range(n_win):
                rows.append({"subject_id": s, "state": state, "window_idx": i,
                             "sigma_openframe": rng.normal(mu, 1.0),
                             "sigma_allframe": rng.normal(mu, 1.0),
                             "closure_frac": 0.0, "no_closure_window": True,
                             "low_closure_window": True})
    return pd.DataFrame(rows)


def test_per_subject_delta_low_minus_high():
    win = _win(["01", "02"], 10.0, 30.0)
    d = fc.per_subject_delta(win, "sigma_openframe", None)
    assert set(d.subject_id) == {"01", "02"}
    assert (d["delta"] > 15).all()          # ~ +20


def test_group_permutation_p_separated_vs_null():
    win_sep = _win([f"{i:02d}" for i in range(6)], 10.0, 40.0, seed=3)
    out = fc.group_permutation_p(win_sep, "sigma_openframe", None, n_perm=300, seed=3)
    assert out["group_delta"] > 0 and out["p_one_tailed"] <= 1 / 301
    win_null = _win([f"{i:02d}" for i in range(6)], 20.0, 20.0, seed=4)
    out0 = fc.group_permutation_p(win_null, "sigma_openframe", None, n_perm=300, seed=4)
    assert out0["p_one_tailed"] > 0.05


def test_sign_test_p():
    assert fc.sign_test_p(19, 19) < 1e-5
    assert fc.sign_test_p(10, 20) > 0.05


# ── closed-eye valid-frame check (D4) ────────────────────────────────


def test_closed_eye_validity_missing_confidence_diagnostic():
    conf = np.array([0.9, 0.9, np.nan, np.nan, 0.3, 0.3])
    dev = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    valid = np.array([True] * 6)
    closed = np.array([False, False, True, True, False, False])
    chk = fc.closed_eye_validity_check(conf, dev, valid, closed, offset=0)
    assert chk["closed_eye"]["n_frames"] == 2
    assert chk["closed_eye"]["conf_present_fraction"] == 0.0        # both closed frames lack confidence
    assert np.isnan(chk["closed_eye"]["conf_median"])
    assert chk["open_eye"]["conf_present_fraction"] == 1.0
    assert chk["open_eye"]["conf_median"] == pytest.approx(0.6)
    assert chk["open_eye"]["conf_ge_thr_fraction"] == pytest.approx(0.5)
    d = chk["_diagnostic"]
    assert d["missing_confidence_fraction"] == pytest.approx(2 / 6)
    assert d["valid_frames_passing_conf_only_because_missing"] == 2  # WHY valid_ratio==1.0


def test_closed_eye_validity_valid_and_finite_fractions():
    conf = np.array([0.9, 0.9, 0.9, 0.9])
    dev = np.array([1.0, np.nan, np.nan, 4.0])
    valid = np.array([True, False, False, True])
    closed = np.array([True, True, False, False])
    chk = fc.closed_eye_validity_check(conf, dev, valid, closed, offset=0)
    assert chk["closed_eye"]["valid_fraction"] == pytest.approx(0.5)
    assert chk["closed_eye"]["dev_finite_fraction"] == pytest.approx(0.5)
    assert chk["open_eye"]["valid_fraction"] == pytest.approx(0.5)


def test_closed_eye_deviation_check_local():
    dev = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    closed = np.array([True, True, True, False, False, False])
    chk = fc.closed_eye_deviation_check(dev, closed, offset=0)
    assert chk["closed_eye"]["dev_finite_fraction"] == pytest.approx(2 / 3)
    assert chk["open_eye"]["dev_finite_fraction"] == 1.0
    assert chk["closed_eye"]["dev_median_px"] == pytest.approx(1.5)
