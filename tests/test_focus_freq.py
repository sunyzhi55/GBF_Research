"""Unit tests for the 30 Hz frequency-domain pure functions (focus_freq).

Run:  pytest tests/test_focus_freq.py -v   (no data / GPU / mediapipe needed)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_freq as ff  # noqa: E402


def _sine(fs, n, freq, amp=1.0):
    t = np.arange(n) / fs
    return amp * np.sin(2 * np.pi * freq * t)


# ── bands ────────────────────────────────────────────────────────────


def test_band_mask_overlap_only_at_boundary():
    # LF [0.1,0.5] and MF [0.5,2.0] share ONLY the 0.5 Hz edge so that
    # trapezoid integration gives LF + MF == TOTAL exactly (the shared bin
    # is half-weighted in each integral).
    freqs = np.linspace(0, 15, 1501)
    lf = ff.band_mask(freqs, *ff.BANDS_30HZ["LF"])
    mf = ff.band_mask(freqs, *ff.BANDS_30HZ["MF"])
    overlap = freqs[lf & mf]
    assert overlap.size <= 1
    if overlap.size == 1:
        assert overlap[0] == pytest.approx(0.5)
    assert freqs[lf].min() >= 0.1 and freqs[lf].max() <= 0.5
    assert freqs[mf].min() >= 0.5 and freqs[mf].max() <= 2.0


def test_band_abs_power_concentrates_at_tone_frequency():
    fs, n = 30.0, 4096
    sig = _sine(fs, n, 0.3)  # inside LF 0.1-0.5
    freqs, psd = ff.welch_segment_psd(sig, fs, nperseg=1024)
    powers = ff.band_powers(freqs, psd)
    assert powers["LF"] > powers["MF"]
    assert powers["LF"] > powers["NOISE"]
    # total 0.1-2 ≈ LF + MF (ULF/noise negligible for a 0.3 Hz tone)
    assert powers["TOTAL"] == pytest.approx(powers["LF"] + powers["MF"], rel=0.05)


def test_normalized_fractions_sum_to_one():
    fs, n = 30.0, 4096
    rng = np.random.default_rng(0)
    sig = _sine(fs, n, 0.3) + _sine(fs, n, 1.0) + rng.normal(0, 0.01, n)
    freqs, psd = ff.welch_segment_psd(sig, fs, nperseg=1024)
    fr = ff.normalized_fractions(freqs, psd)
    assert fr["LF_frac"] + fr["MF_frac"] == pytest.approx(1.0, abs=1e-6)


# ── welch windows ────────────────────────────────────────────────────


def test_welch_window_psds_shape_and_step():
    fs, n, nperseg = 30.0, 9000, 1024
    sig = np.random.default_rng(1).normal(0, 1, n)
    freqs, psds, centers = ff.welch_window_psds(sig, fs, nperseg=nperseg, noverlap=0.5)
    step = nperseg - nperseg // 2
    expected = len(range(0, n - nperseg + 1, step))
    assert psds.shape == (expected, nperseg // 2 + 1)
    assert centers.shape == (expected,)
    assert freqs.shape == (nperseg // 2 + 1,)


def test_window_psd_matches_scipy_welch_scale():
    """Mean of per-window PSDs ≈ scipy segment-averaged Welch PSD."""
    from scipy import signal as spsig

    fs, n, nperseg = 30.0, 9000, 1024
    sig = np.random.default_rng(2).normal(5.0, 2.0, n)
    freqs_w, psds, _ = ff.welch_window_psds(sig, fs, nperseg=nperseg, noverlap=0.5)
    mean_psd = psds.mean(axis=0)
    f_s, p_s = spsig.welch(sig, fs=fs, window="hann", nperseg=nperseg,
                           noverlap=nperseg // 2, detrend="constant", average="mean")
    assert np.allclose(freqs_w, f_s)
    # same physical scale (allow small averaging-count differences)
    assert np.allclose(mean_psd, p_s, rtol=0.15, atol=1e-9)


def test_welch_handles_short_signal_without_crash():
    freqs, psds, centers = ff.welch_window_psds(np.ones(50), 30.0, nperseg=1024)
    assert psds.shape[0] >= 1  # window shrunk, not crashed
    f2, p2 = ff.welch_segment_psd(np.ones(4), 30.0, nperseg=1024)
    assert np.all(np.isfinite(p2))


# ── D_alert ──────────────────────────────────────────────────────────


def test_d_alert_low_focus_farther_than_high_focus():
    rng = np.random.default_rng(3)
    high = rng.normal(0, 1, size=(200, 10))
    low = high.mean(axis=0) + 6.0 + rng.normal(0, 1, size=(200, 10))  # shifted away
    high_z = ff.standardize_with_reference(high, high)
    low_z = ff.standardize_with_reference(low, high)
    centers = ff.d_alert_library(high_z, k=4, seed=42)
    d_high = ff.d_alert_distances(high_z, centers)
    d_low = ff.d_alert_distances(low_z, centers)
    assert np.median(d_low) > np.median(d_high)


def test_standardize_with_reference_zero_mean_unit_sd_on_ref():
    rng = np.random.default_rng(4)
    ref = rng.normal(3.0, 5.0, size=(100, 4))
    z = ff.standardize_with_reference(ref, ref)
    assert np.allclose(z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(z.std(axis=0), 1, atol=1e-9)


# ── permutation ──────────────────────────────────────────────────────


def test_permutation_detects_lf_drop():
    rng = np.random.default_rng(5)
    high = rng.normal(10.0, 1.0, size=120)
    low = rng.normal(6.0, 1.0, size=120)  # LF drops in low focus
    out = ff.permutation_delta_lf(high, low, n_perm=2000, seed=42)
    assert out["delta_lf_obs"] < 0
    assert out["p_one_tailed"] < 0.05


def test_permutation_null_is_not_significant():
    rng = np.random.default_rng(6)
    high = rng.normal(8.0, 1.0, size=120)
    low = rng.normal(8.0, 1.0, size=120)  # no difference
    out = ff.permutation_delta_lf(high, low, n_perm=2000, seed=42)
    assert out["p_one_tailed"] > 0.05


def test_permutation_handles_tiny_input():
    out = ff.permutation_delta_lf(np.array([1.0]), np.array([2.0, 3.0]), n_perm=100)
    assert not np.isfinite(out["p_one_tailed"])
