"""30 Hz native frequency-domain functions (supervisor plan 20260914, §12.4-§12.6).

Pure numpy/scipy, fully seeded, no plotting/IO so the numerics stay testable.

Key口径 differences from the deprecated W=256 short-time FFT pipeline
(``analysis/fft_features.py``):

  * sampling: 30 Hz native, NO down/up-sampling (Nyquist = 15 Hz);
  * Welch windows 512/1024/2048 (17.07/34.13/68.27 s), 50 % overlap, Hann;
  * bands: ULF <0.1, LF 0.1-0.5, MF 0.5-2, ABSOLUTE TOTAL 0.1-2 Hz,
    noise-sensitive 2-15 Hz (REPORT ONLY, never a physiological claim);
  * absolute band power (not just normalised fraction) is the primary
    evidence for frequency redistribution H2'';
  * D_alert (renamed d_min) = distance of a window's 0.1-2 Hz frequency
    vector to the nearest HIGH-FOCUS cluster centre.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid

# Frequency bands of the 20260914 plan. (lo, hi) in Hz, applied as
# lo <= f <= hi. ULF/LF/MF/NOISE are disjoint; TOTAL deliberately spans
# LF+MF and is reported separately as the absolute 0.1-2 Hz power.
BANDS_30HZ: dict[str, tuple[float, float]] = {
    "ULF": (0.0, 0.1),
    "LF": (0.1, 0.5),
    "MF": (0.5, 2.0),
    "TOTAL": (0.1, 2.0),
    "NOISE": (2.0, 15.0),
}
PRIMARY_NPERSEG = 512
WELCH_NPERSEG_CHOICES = (512, 1024, 2048)
ALERT, FATIGUE = "alert", "fatigue"  # high-focus / low-focus


def band_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    freqs = np.asarray(freqs, dtype=np.float64)
    return (freqs >= lo) & (freqs <= hi)


def band_abs_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    """Absolute band power = integral of the one-sided PSD over [lo, hi] (units^2).

    Trapezoid integration over the Welch frequency grid; this is the
    quantity the plan calls "绝对功率" (contrast with normalised fraction).
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    m = band_mask(freqs, lo, hi)
    if m.sum() < 2:
        return float(psd[m].sum() * (freqs[1] - freqs[0])) if m.any() else float("nan")
    return float(trapezoid(psd[m], freqs[m]))


def band_powers(freqs: np.ndarray, psd: np.ndarray, bands: dict | None = None) -> dict[str, float]:
    bands = bands or BANDS_30HZ
    return {name: band_abs_power(freqs, psd, lo, hi) for name, (lo, hi) in bands.items()}


def normalized_fractions(freqs: np.ndarray, psd: np.ndarray) -> dict[str, float]:
    """Normalised band fractions over the 0.1-2 Hz reliable band (辅助 only).

    The plan warns the normalised LF/MF fractions are an identity (they sum
    to 1) and cannot serve as independent evidence; they are reported for
    continuity with the deprecated pipeline, never as the main claim.
    """
    total = band_abs_power(freqs, psd, *BANDS_30HZ["TOTAL"])
    if not np.isfinite(total) or total <= 0:
        return {"LF_frac": float("nan"), "MF_frac": float("nan")}
    lf = band_abs_power(freqs, psd, *BANDS_30HZ["LF"])
    mf = band_abs_power(freqs, psd, *BANDS_30HZ["MF"])
    return {"LF_frac": float(lf / total), "MF_frac": float(mf / total)}


def welch_segment_psd(
    signal: np.ndarray, fs: float, nperseg: int = PRIMARY_NPERSEG, noverlap: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """Segment-averaged Welch PSD (scipy.signal.welch, Hann, 50 % overlap).

    Returns (freqs, psd). If the signal is shorter than one window the
    window is shrunk to the largest power-of-two <= len(signal) so the call
    never crashes on short mock/edge segments.
    """
    from scipy import signal as spsig

    sig = np.asarray(signal, dtype=np.float64)
    sig = sig[np.isfinite(sig)]
    nperseg = int(min(nperseg, sig.size))
    if nperseg < 8:
        freqs = np.fft.rfftfreq(max(sig.size, 2), d=1.0 / fs)
        return freqs, np.zeros_like(freqs)
    nover = int(nperseg * noverlap)
    freqs, psd = spsig.welch(
        sig, fs=fs, window="hann", nperseg=nperseg, noverlap=nover,
        detrend="constant", average="mean",
    )
    return np.asarray(freqs), np.asarray(psd)


def welch_window_psds(
    signal: np.ndarray, fs: float, nperseg: int = PRIMARY_NPERSEG, noverlap: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-Welch-window one-sided PSDs (NOT averaged) for window-level analyses.

    Returns (freqs [nf], psds [n_windows, nf], centers_s [n_windows]).
    Manual segmentation reproduces scipy Welch's scaling so that the
    window-level and segment-level powers are on the same physical scale.
    """
    sig = np.asarray(signal, dtype=np.float64)
    sig = sig[np.isfinite(sig)]
    n = sig.size
    nperseg = int(min(nperseg, n))
    if nperseg < 8:
        return np.zeros(0), np.zeros((0, 0)), np.zeros(0)
    step = max(1, nperseg - int(nperseg * noverlap))
    win = np.hanning(nperseg)
    scale = fs * float(np.sum(win ** 2))
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    psds: list[np.ndarray] = []
    centers: list[float] = []
    for start in range(0, n - nperseg + 1, step):
        seg = sig[start : start + nperseg]
        seg = seg - seg.mean()
        spec = np.fft.rfft(seg * win)
        psd = (np.abs(spec) ** 2) / scale
        if nperseg % 2 == 0:
            psd[1:-1] *= 2.0
        else:
            psd[1:] *= 2.0
        psds.append(psd)
        centers.append((start + nperseg / 2.0) / fs)
    if not psds:
        return freqs, np.zeros((0, freqs.size)), np.zeros(0)
    return freqs, np.stack(psds), np.asarray(centers)


def window_band_series(
    freqs: np.ndarray, psds: np.ndarray, bands: tuple[str, ...] = ("LF", "MF", "TOTAL")
) -> dict[str, np.ndarray]:
    """Per-window absolute power for each requested band -> {band: [n_windows]}."""
    out: dict[str, np.ndarray] = {}
    for name in bands:
        lo, hi = BANDS_30HZ[name]
        m = band_mask(freqs, lo, hi)
        if psds.shape[0] == 0:
            out[name] = np.zeros(0)
            continue
        if m.sum() < 2:
            df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
            out[name] = psds[:, m].sum(axis=1) * df
        else:
            out[name] = trapezoid(psds[:, m], freqs[m], axis=1)
    return out


def reliable_band_vector(freqs: np.ndarray, psds: np.ndarray) -> np.ndarray:
    """Window frequency vectors restricted to the 0.1-2 Hz reliable band.

    This is the "窗口频域向量" of §12.5 used to build the D_alert library.
    Returns [n_windows, n_bins_in_band].
    """
    m = band_mask(freqs, *BANDS_30HZ["TOTAL"])
    if psds.shape[0] == 0 or m.sum() == 0:
        return np.zeros((psds.shape[0], 0))
    return psds[:, m]


# ──────────────────────────────────────────────────────────────────────
# D_alert (§12.5) — distance to the nearest HIGH-FOCUS pattern centre
# ──────────────────────────────────────────────────────────────────────


def standardize_with_reference(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """z-score ``x`` using the mean/std of ``ref`` (the high-focus windows).

    Standardising with HIGH-FOCUS statistics only keeps the library
    definition independent of the low-focus data (no label leakage into the
    reference scale).
    """
    mu = np.asarray(ref, dtype=np.float64).mean(axis=0)
    sd = np.asarray(ref, dtype=np.float64).std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (np.asarray(x, dtype=np.float64) - mu) / sd


def d_alert_library(high_vectors_z: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    """K-Means centres on the (standardised) HIGH-FOCUS frequency vectors."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=int(k), random_state=seed, n_init=10).fit(high_vectors_z)
    return km.cluster_centers_


def d_alert_distances(vectors_z: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Per-window distance to the nearest high-focus centre."""
    v = np.asarray(vectors_z, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    if v.shape[0] == 0 or c.shape[0] == 0:
        return np.zeros(v.shape[0])
    return np.linalg.norm(v[:, None, :] - c[None, :, :], axis=2).min(axis=1)


# ──────────────────────────────────────────────────────────────────────
# §12.6 window-level condition-label permutation for ΔLF
# ──────────────────────────────────────────────────────────────────────


def permutation_delta_lf(
    lf_high: np.ndarray,
    lf_low: np.ndarray,
    n_perm: int = 10_000,
    seed: int = 42,
) -> dict:
    """Window-level label permutation test for one subject's ΔLF.

    Observed ΔLF = mean(LF | low-focus windows) − mean(LF | high-focus
    windows); the frequency-redistribution hypothesis expects ΔLF < 0.
    Permutation reassigns the pooled window LF values into two groups of
    the ORIGINAL sizes (preserving the block/count structure), breaking the
    condition↔time link. One-tailed p = fraction of permuted ΔLF at or
    below the observed value (the plan's "真实 ΔLF < 第 5 百分位").
    """
    hi = np.asarray(lf_high, dtype=np.float64)
    lo = np.asarray(lf_low, dtype=np.float64)
    hi = hi[np.isfinite(hi)]
    lo = lo[np.isfinite(lo)]
    n_hi, n_lo = hi.size, lo.size
    if n_hi < 2 or n_lo < 2:
        return {"n_high": n_hi, "n_low": n_lo, "delta_lf_obs": float("nan"),
                "p_one_tailed": float("nan"), "perm_5pct": float("nan"), "n_perm": 0}
    pooled = np.concatenate([hi, lo])
    delta_obs = float(lo.mean() - hi.mean())
    rng = np.random.default_rng(seed)
    n = pooled.size
    count = 0
    perm_deltas = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(n)
        ph = pooled[perm[:n_hi]]
        pl = pooled[perm[n_hi:]]
        d = pl.mean() - ph.mean()
        perm_deltas[i] = d
        if d <= delta_obs:
            count += 1
    p_one = (1.0 + count) / (1.0 + n_perm)
    return {
        "n_high": int(n_hi),
        "n_low": int(n_lo),
        "delta_lf_obs": delta_obs,
        "p_one_tailed": float(p_one),
        "perm_5pct": float(np.percentile(perm_deltas, 5)),
        "perm_mean": float(perm_deltas.mean()),
        "n_perm": int(n_perm),
    }
