"""Pure functions for the FFT frequency-domain verification (plan v3, exp. 6).

Keeps the numerics testable and separate from the plotting/IO in
``scripts/fft_fingerprint_analysis.py``.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

ALERT, FATIGUE = "alert", "fatigue"


def fft_features(window: np.ndarray, n_coefficients: int) -> np.ndarray:
    """Magnitude of the first ``n_coefficients`` rfft coefficients (incl. DC).

    The magnitude spectrum captures the window's fluctuation rhythm without
    any distributional assumption.
    """
    spec = np.fft.rfft(np.asarray(window, dtype=np.float64))
    return np.abs(spec[:n_coefficients]).astype(np.float64)


def normalized_psd(window: np.ndarray) -> np.ndarray:
    """Power spectral density normalised to unit total power, DC excluded.

    Normalisation removes inter-individual absolute-amplitude differences so
    that only the relative energy distribution across frequencies is compared.
    """
    power = np.abs(np.fft.rfft(np.asarray(window, dtype=np.float64))) ** 2
    power = power[1:]
    total = power.sum()
    return power / total if total > 0 else power


def band_edges(window_size: int, fps: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Frequency axis (DC excluded, matching ``normalized_psd``) and the
    LF/MF/HF band masks: LF 0.1-0.5 Hz (sustained anchoring), MF 0.5-2 Hz
    (saccade planning/correction), HF >2 Hz (micro-saccades/physiological
    noise/estimator residuals)."""
    freqs = np.fft.rfftfreq(window_size, d=1.0 / fps)
    freqs = freqs[1:]
    masks = {
        "LF": (freqs >= 0.1) & (freqs <= 0.5),
        "MF": (freqs > 0.5) & (freqs <= 2.0),
        "HF": freqs > 2.0,
    }
    return freqs, masks


def paired_delta_summary(
    alert_medians: dict[str, float],
    fatigue_medians: dict[str, float],
    metric_label: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Paired statistics on per-subject medians with BIDIRECTIONAL counts.

    Reports ``n_up`` / ``n_down`` (how many participants' Fatigue median
    exceeds / falls below their Alert median) instead of a single
    direction-specific consistency — this removes the ambiguity that made
    direction-neutral bands (e.g. MF) look like failures.
    """
    subjects = sorted(set(alert_medians) & set(fatigue_medians))
    a = np.array([alert_medians[s] for s in subjects], dtype=np.float64)
    f = np.array([fatigue_medians[s] for s in subjects], dtype=np.float64)
    diff = f - a
    try:
        _, p_two = sps.wilcoxon(f, a, alternative="two-sided")
    except ValueError:
        p_two = 1.0
    try:
        _, p_up = sps.wilcoxon(f, a, alternative="greater")
    except ValueError:
        p_up = 1.0
    try:
        _, p_down = sps.wilcoxon(f, a, alternative="less")
    except ValueError:
        p_down = 1.0
    sd = diff.std(ddof=1)
    dz = float(diff.mean() / sd) if sd > 0 else float("nan")
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, diff.size, size=diff.size)
        s = diff[idx].std(ddof=1)
        boots.append(diff[idx].mean() / s if s > 0 else np.nan)
    boots = np.asarray([b for b in boots if np.isfinite(b)])
    dz_ci = tuple(np.percentile(boots, [2.5, 97.5])) if boots.size else (float("nan"), float("nan"))
    return {
        "metric": metric_label,
        "n_subjects": len(subjects),
        "alert_median_of_medians": float(np.median(a)),
        "fatigue_median_of_medians": float(np.median(f)),
        "delta_median_of_medians": float(np.median(diff)),
        "n_up": int(np.sum(diff > 0)),
        "n_down": int(np.sum(diff < 0)),
        "p_wilcoxon_two_sided": float(p_two),
        "p_up": float(p_up),
        "p_down": float(p_down),
        "cohen_dz": dz,
        "dz_ci_low": float(dz_ci[0]),
        "dz_ci_high": float(dz_ci[1]),
    }
