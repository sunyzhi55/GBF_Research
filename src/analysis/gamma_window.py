"""Per-window Gamma fitting over the existing ADF extraction pipeline.

Experiment 1 of the core-experiment plan v3 (supervisor 20260831):

  For every sliding window (W=256, S=128) of every FatigueGuard sequence,
  fit a Gamma distribution by maximum likelihood to the gaze-target
  deviation sequence and record (k_hat, theta_hat), the robust width
  descriptors sigma (std) and IQR, plus per-window goodness-of-fit (KS)
  and quality counters. These per-window tables are the input of the
  delta-theta framework (experiment 2/3), the DANN decoupling experiment
  (experiment 4) and the LOSO delta-feature classifier (experiment 5).

  In the same pass we also extract window-level facial-appearance features
  (flattened facial landmarks, window mean/std) for the negative control,
  which are reduced to 2-D via PCA.

Design notes
------------
* Deviation source reuses ``compute_adf_features`` (channel 0 = drift),
  i.e. the exact feature pipeline of the AAAI paper (field
  ``deviation_px_before_calibrate`` with the calibrated-gaze fallback).
* By default the Gamma fit uses RAW pixel deviations (physical units).
  Gamma shape k is invariant under any linear rescaling, so k results are
  identical under per-sample normalisation; theta is reported in pixels.
  ``per_sample_norm=True`` is available for sensitivity analysis.
* Windows whose values are constant/non-finite produce NaN parameters and
  are excluded downstream (counted in the summary).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats as sps

from data.features import compute_adf_features
from data.io import SequenceInfo, iter_jsonl, parse_points

DEFAULT_EPS = 1.0e-6


@dataclass(frozen=True)
class WindowGammaRecord:
    subject_id: str
    task_type: str
    state: str  # "alert" | "fatigue"
    window_idx: int
    window_start: int
    seq_name: str
    n_frames: int
    n_invalid_frames: int  # non-finite or zero-clipped frames inside window
    k_hat: float
    theta_hat: float
    loglik_mean: float
    ks_stat: float
    ks_p: float
    mean_dev: float
    std_dev: float
    iqr: float  # interquartile range of the raw deviations (robust width, supervisor plan v3)

    def to_dict(self) -> dict:
        return asdict(self)


def window_iqr(values: np.ndarray) -> float:
    """Interquartile range of a window's raw deviations (plan v3 实验一)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 4:
        return float("nan")
    q25, q75 = np.percentile(v, [25, 75])
    return float(q75 - q25)


def sliding_window_starts(n: int, window_size: int, stride: int) -> list[int]:
    if n < window_size:
        return []
    return list(range(0, n - window_size + 1, stride))


def fit_gamma_mle(
    values: np.ndarray,
    eps: float = DEFAULT_EPS,
) -> tuple[float, float, float, float, float, int]:
    """MLE Gamma fit with loc=0 (same estimator as the paper's
    ReferenceDistribution: scipy.stats.gamma.fit(floc=0)).

    Returns (k_hat, theta_hat, loglik_mean, ks_stat, ks_p, n_invalid).
    NaN parameters signal an unusable window.
    """
    raw = np.asarray(values, dtype=np.float64)
    finite = raw[np.isfinite(raw)]
    n_invalid = int(raw.size - finite.size)
    if finite.size:
        n_invalid += int(np.sum(finite <= 0.0))
    clean = np.clip(finite, eps, None) if finite.size else finite
    if clean.size < 32 or not np.all(np.isfinite(clean)) or np.ptp(clean) <= 0:
        return (float("nan"),) * 5 + (n_invalid,)
    try:
        k, loc, scale = sps.gamma.fit(clean, floc=0.0)
        if not (np.isfinite(k) and np.isfinite(scale) and k > 0 and scale > 0):
            return (float("nan"),) * 5 + (n_invalid,)
        logpdf = sps.gamma.logpdf(clean, k, loc=0.0, scale=scale)
        ll = float(np.mean(logpdf[np.isfinite(logpdf)])) if np.any(np.isfinite(logpdf)) else float("nan")
        ks = sps.kstest(clean, "gamma", args=(k, 0.0, scale))
        return float(k), float(scale), ll, float(ks.statistic), float(ks.pvalue), n_invalid
    except Exception:
        return (float("nan"),) * 5 + (n_invalid,)


def sequence_state(seq: SequenceInfo) -> str:
    return "alert" if seq.label == 0 else "fatigue"


def fit_windows_for_drift(
    drift: np.ndarray,
    subject_id: str,
    task_type: str,
    state: str,
    seq_name: str,
    window_size: int = 256,
    stride: int = 128,
    eps: float = DEFAULT_EPS,
) -> list[WindowGammaRecord]:
    """Fit per-window Gamma parameters over a 1-D drift series.

    Shared by every input adapter (FatigueGuard JSONL, GAIPAT, plain-text
    ``all_errors.txt``) so all formats yield the identical table schema.
    """
    out: list[WindowGammaRecord] = []
    for wi, start in enumerate(sliding_window_starts(len(drift), window_size, stride)):
        window = drift[start : start + window_size]
        k, theta, ll, ks_s, ks_p, n_inv = fit_gamma_mle(window, eps=eps)
        out.append(
            WindowGammaRecord(
                subject_id=subject_id,
                task_type=task_type,
                state=state,
                window_idx=wi,
                window_start=start,
                seq_name=seq_name,
                n_frames=int(window.size),
                n_invalid_frames=n_inv,
                k_hat=k,
                theta_hat=theta,
                loglik_mean=ll,
                ks_stat=ks_s,
                ks_p=ks_p,
                mean_dev=float(np.nanmean(window)) if window.size else float("nan"),
                std_dev=float(np.nanstd(window, ddof=1)) if window.size > 1 else float("nan"),
                iqr=window_iqr(window),
            )
        )
    return out


def extract_sequence_windows(
    seq: SequenceInfo,
    records: list[dict],
    window_size: int = 256,
    stride: int = 128,
    local_mean_size: int = 16,
    per_sample_norm: bool = False,
    eps: float = DEFAULT_EPS,
) -> tuple[list[WindowGammaRecord], np.ndarray]:
    """Extract Gamma-parameter records for one FatigueGuard JSONL sequence;
    also return the raw drift channel for later histogram plotting."""
    adf = compute_adf_features(records, seq.task_type, local_mean_size, per_sample_norm)
    drift = np.asarray(adf[:, 0], dtype=np.float64)
    state = sequence_state(seq)
    out = fit_windows_for_drift(
        drift, seq.subject_id, seq.task_type, state, seq.path.name,
        window_size=window_size, stride=stride, eps=eps,
    )
    return out, drift


# ──────────────────────────────────────────────────────────────────────
# Subject-state AGGREGATED fitting (supervisor revision 20260830)
#
# The fitting unit moves from "single 256-frame sliding window" to "one
# subject's FULL state data": every raw frame of that subject-state is
# pooled exactly once (no window overlap/duplication), then a single
# Gamma MLE is fit on the pooled vector (n >> 5000). This removes the
# small-sample MLE instability of per-window k-hat.
# ──────────────────────────────────────────────────────────────────────


def _aggregated_row(
    subject_id: str,
    task_mode: str,
    state: str,
    parts: list[np.ndarray],
    eps: float,
) -> dict:
    drift = np.concatenate(parts) if len(parts) > 1 else parts[0]
    k, theta, ll, ks_s, ks_p, n_inv = fit_gamma_mle(drift, eps=eps)
    return {
        "subject_id": subject_id,
        "task_mode": task_mode,  # "all" = pooled across tasks (primary), or easy/hard/...
        "state": state,
        "k_hat": k,
        "theta_hat": theta,
        "loglik_mean": ll,
        "ks_stat": ks_s,
        "ks_p": ks_p,
        "sample_count": int(drift.size - n_inv),  # frames actually used by the fit
        "n_frames_total": int(drift.size),
        "n_invalid_frames": int(n_inv),
        "n_sequences": len(parts),
    }


def build_aggregated_rows(
    drift_records: list[tuple[str, str, str, np.ndarray]],
    eps: float = DEFAULT_EPS,
) -> list[dict]:
    """Build the aggregated Gamma table (gamma_params_aggregated.csv).

    Parameters
    ----------
    drift_records : one tuple ``(subject_id, task_type, state, drift)`` per
        source sequence, where ``drift`` is the RAW per-frame deviation
        series (each frame counted exactly once — sliding windows are NOT
        concatenated, so overlapping strides cause no double counting).

    Returns rows for every (subject, state) pooled across tasks
    (``task_mode == "all"`` — the primary 40-row table) plus one row per
    (subject, task, state) for per-task robustness checks.
    """
    pool: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for subj, task, state, drift in drift_records:
        pool.setdefault((subj, task, state), []).append(np.asarray(drift, dtype=np.float64))

    subjects = sorted({r[0] for r in drift_records})
    tasks = sorted({r[1] for r in drift_records})
    rows: list[dict] = []
    for subj in subjects:
        for state in ("alert", "fatigue"):
            parts = [d for (s, t, st), ds in pool.items() if s == subj and st == state for d in ds]
            if parts:
                rows.append(_aggregated_row(subj, "all", state, parts, eps))
            for task in tasks:
                parts = [
                    d for (s, t, st), ds in pool.items()
                    if s == subj and t == task and st == state for d in ds
                ]
                if parts:
                    rows.append(_aggregated_row(subj, task, state, parts, eps))
    return rows


# ──────────────────────────────────────────────────────────────────────
# Facial-appearance features (negative control, Level 4)
# ──────────────────────────────────────────────────────────────────────


def extract_frame_landmarks(records: list[dict], landmark_dim: int = 70) -> np.ndarray:
    """Per-frame flattened facial landmarks [N, landmark_dim].

    Mirrors ``extract_eye_records`` of the published MMD analysis:
    shorter vectors are zero-padded, longer truncated, missing frames
    zero-filled. The output width is fixed to ``landmark_dim`` so that
    features are consistent across sequences.
    Primary source: ``facial_landmark_35``; fallback: ``RetinaFace_landmarks``.
    """
    has_landmarks = False
    for rec in records:
        pts = parse_points(rec.get("facial_landmark_35")) or parse_points(rec.get("RetinaFace_landmarks"))
        if pts:
            has_landmarks = True
            break
    if not has_landmarks:
        return np.zeros((len(records), 0), dtype=np.float32)

    use_dim = landmark_dim if landmark_dim else 70
    frames = np.zeros((len(records), use_dim), dtype=np.float32)
    for i, rec in enumerate(records):
        pts = parse_points(rec.get("facial_landmark_35")) or parse_points(rec.get("RetinaFace_landmarks"))
        if not pts:
            continue
        flat = np.asarray(pts, dtype=np.float32).flatten()[:use_dim]
        frames[i, : flat.size] = flat
    return frames


def extract_facial_window_features(
    records: list[dict],
    window_size: int = 256,
    stride: int = 128,
    landmark_dim: int = 70,
) -> np.ndarray:
    """Window-level facial features: [window_mean, window_std] of the
    flattened landmarks -> [n_windows, 2 * D]."""
    frames = extract_frame_landmarks(records, landmark_dim)
    if frames.shape[1] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    rows: list[np.ndarray] = []
    for start in sliding_window_starts(len(frames), window_size, stride):
        w = frames[start : start + window_size]
        rows.append(np.concatenate([w.mean(axis=0), w.std(axis=0, ddof=0)]))
    if not rows:
        return np.zeros((0, 2 * frames.shape[1]), dtype=np.float32)
    return np.stack(rows).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────
# Helpers for downstream analysis
# ──────────────────────────────────────────────────────────────────────


def subject_state_points(
    df,
    task_mode: str = "all",
    k_col: str = "k_hat",
    theta_col: str = "theta_hat",
    mode_column: str = "task_type",
):
    """Aggregate a parameter table into per-subject state points.

    mode_column semantics:
      * "task_type" (window-level table): task_mode "all"/"both" keeps
        every row (per-task filtering otherwise);
      * "task_mode" (aggregated table): rows are tagged easy/hard/all
        explicitly, so task_mode is always matched EXACTLY (the "all"
        rows are the pooled-across-tasks fits, each frame counted once).
    """
    sub = df
    if mode_column == "task_mode":
        sub = sub[sub[mode_column] == task_mode]
    elif task_mode not in ("all", "both", "all_tasks"):
        sub = sub[sub[mode_column] == task_mode]
    sub = sub[np.isfinite(sub[k_col]) & np.isfinite(sub[theta_col])]
    points: dict[tuple[str, str], np.ndarray] = {}
    windows: dict[tuple[str, str], np.ndarray] = {}
    for (subj, state), grp in sub.groupby(["subject_id", "state"]):
        vals = grp[[k_col, theta_col]].to_numpy(dtype=np.float64)
        windows[(subj, state)] = vals
        points[(subj, state)] = vals.mean(axis=0)
    return points, windows
