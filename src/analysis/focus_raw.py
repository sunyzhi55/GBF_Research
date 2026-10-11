"""Raw per-window loaders for the GBF pipeline (deviation distance + facial control).

Both the MMD experiment (``focus30_mmd.py``) and the joint-separability experiment
(``focus30_separability.py``) need window-level features computed straight from the
raw JSONL rather than from the operator feature table:

  * **deviation** — the GBF signal itself: per-window ``[mean, std]`` of the
    gaze-target deviation distance (FatigueGuard ``deviation_px`` via
    ``compute_gbf_features`` ch0; GAIPAT ``deviation_cm``). This mirrors the
    original ``ADF_intra_inter_group_MMD`` representation.
  * **facial** — the non-gaze negative control: per-window ``[mean, std]`` of the
    flattened ``facial_landmark_35`` (NO pitch_yaw / head pose — that is the gaze
    channel; see ``focus30_nongaze_control.py``).

Keeping the loaders here avoids duplicating the JSONL walk across scripts and
reuses the shared ``data.features`` / ``gamma_window`` extractors so the deviation
is byte-for-byte the operator's source signal.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

GAIPAT_RE = re.compile(
    r"^(?P<subject>\d+)_(?P<task>\w+)_(?P<step>\d+)_(?P<event>\w+)_(?P<block>\d+)_(?P<label>\d+)\.jsonl$",
    re.I,
)


def _window_mean_std(x: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """Per-window [mean, std] of a 1-D series -> [n_windows, 2]."""
    from analysis.gamma_window import sliding_window_starts

    x = np.asarray(x, dtype=np.float64)
    rows = []
    for st in sliding_window_starts(x.size, window_size, stride):
        w = x[st : st + window_size]
        if w.size < 2:
            continue
        rows.append([float(w.mean()), float(w.std(ddof=0))])
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 2))


def fg_raw_window_table(
    data_root: str | Path,
    window_size: int = 256,
    stride: int = 128,
    local_mean_size: int = 16,
    per_sample_norm: bool = False,
    landmark_dim: int = 70,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """FatigueGuard per-window deviation + facial tables.

    Returns ``(meta, dev_mat, face_mat)`` where ``meta`` has one row per window
    (subject_id / task_type / state), ``dev_mat`` is ``[n, 2]`` = [mean, std] of
    the deviation distance, and ``face_mat`` is ``[n, 2*landmark_dim]`` =
    [mean, std] of the flattened facial landmarks (``None`` if the field is
    absent everywhere). Rows are aligned across the three outputs.
    """
    from data.features import compute_gbf_features
    from data.io import discover_sequences, iter_jsonl
    from analysis.gamma_window import extract_frame_landmarks, sliding_window_starts

    root = Path(data_root)
    seqs = [s for s in discover_sequences(root) if s.path.exists()]
    meta_rows: list[dict] = []
    dev_rows: list[list[float]] = []
    face_rows: list[np.ndarray] = []
    face_dim = 0
    for seq in seqs:
        records = list(iter_jsonl(seq.path))
        if len(records) < window_size:
            continue
        state = "alert" if seq.label == 0 else "fatigue"  # FatigueGuard: label 0 = high focus
        chan = compute_gbf_features(records, seq.task_type, local_mean_size, per_sample_norm)
        drift = np.asarray(chan[:, 0], dtype=np.float64)
        frames_lm = extract_frame_landmarks(records, landmark_dim)
        have_face = frames_lm.shape[1] > 0
        for st in sliding_window_starts(len(drift), window_size, stride):
            w = drift[st : st + window_size]
            if w.size < 2:
                continue
            meta_rows.append({"subject_id": seq.subject_id, "task_type": seq.task_type, "state": state})
            dev_rows.append([float(w.mean()), float(w.std(ddof=0))])
            if have_face:
                wl = frames_lm[st : st + window_size]
                face_rows.append(np.concatenate([wl.mean(axis=0), wl.std(axis=0, ddof=0)]))
        if have_face:
            face_dim = 2 * frames_lm.shape[1]
    meta = pd.DataFrame(meta_rows)
    dev = np.asarray(dev_rows, dtype=np.float64) if dev_rows else np.zeros((0, 2))
    if face_rows and len(face_rows) == len(meta_rows) and face_dim > 0:
        face: np.ndarray | None = np.stack(face_rows).astype(np.float64)
    else:
        face = None
    return meta, dev, face


def gaipat_raw_window_table(
    gaipat_root: str | Path,
    window_size: int = 128,
    stride: int = 64,
    per_sample_norm: bool = False,
) -> tuple[pd.DataFrame, np.ndarray]:
    """GAIPAT per-window deviation table (``deviation_cm``); no facial channel.

    Returns ``(meta, dev_mat)`` with ``meta`` rows subject_id / task_type(event) /
    state (focused->alert, distracted->fatigue) and ``dev_mat`` ``[n, 2]``.
    """
    from data.io import iter_jsonl

    root = Path(gaipat_root)
    meta_rows: list[dict] = []
    dev_rows: list[list[float]] = []
    for p in sorted(root.rglob("*.jsonl")):
        m = GAIPAT_RE.match(p.name)
        if not m:
            continue
        label = int(m.group("label"))
        if label not in (0, 1):
            continue
        state = "alert" if label == 1 else "fatigue"  # GAIPAT: label 1 = focused = high focus
        records = list(iter_jsonl(p))
        drift = np.array([float(r.get("deviation_cm", 0.0)) for r in records], dtype=np.float64)
        if drift.size < window_size:
            continue
        if per_sample_norm:
            lo, hi = float(drift.min()), float(drift.max())
            drift = (drift - lo) / (hi - lo + 1e-8)
        dev = _window_mean_std(drift, window_size, stride)
        for i in range(dev.shape[0]):
            meta_rows.append({"subject_id": m.group("subject"), "task_type": m.group("event").lower(),
                              "state": state})
            dev_rows.append(dev[i].tolist())
    meta = pd.DataFrame(meta_rows)
    dev = np.asarray(dev_rows, dtype=np.float64) if dev_rows else np.zeros((0, 2))
    return meta, dev


def facial_pca_windows(face_mat: np.ndarray, meta: pd.DataFrame, n_components: int = 2,
                       seed: int = 42) -> pd.DataFrame:
    """Pooled-PCA the per-window facial [mean,std] matrix -> meta + pc1/pc2 columns."""
    from sklearn.decomposition import PCA

    out = meta.copy()
    if face_mat is None or face_mat.shape[1] < 2 or face_mat.shape[0] != len(meta):
        for i in range(1, n_components + 1):
            out[f"pc{i}"] = np.nan
        return out
    keep = np.isfinite(face_mat).all(axis=1)
    proj = np.full((face_mat.shape[0], n_components), np.nan)
    if keep.sum() >= max(10, n_components + 1):
        pca = PCA(n_components=n_components, random_state=seed)
        proj[keep] = pca.fit_transform(face_mat[keep])
    for i in range(n_components):
        out[f"pc{i + 1}"] = proj[:, i]
    return out
