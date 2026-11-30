from __future__ import annotations

import numpy as np

from data.io import parse_points


def nearest_target_distance(
    gaze_xy: np.ndarray,
    target_xy: np.ndarray | list[float] | list[list[float]],
) -> float:
    gaze = np.asarray(gaze_xy, dtype=np.float32).reshape(2)
    targets = np.asarray(parse_points(target_xy), dtype=np.float32)
    if targets.size == 0:
        return 0.0
    distances = np.linalg.norm(targets.reshape(-1, 2) - gaze[None, :], axis=1)
    return float(distances.min())


def sliding_mean(values: np.ndarray, window_size: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("sliding_mean expects a 1-D array")
    if window_size <= 1:
        return values.copy()
    output = np.empty_like(values)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    for idx in range(len(values)):
        start = max(0, idx - window_size + 1)
        output[idx] = (cumsum[idx + 1] - cumsum[start]) / (idx - start + 1)
    return output


def compute_gbf_features(
    records: list[dict],
    task_type: str,
    local_mean_size: int = 16,
    per_sample_norm: bool = False,
    deviation_field: str | None = None,
    stats: dict | None = None,
) -> np.ndarray:
    """Per-frame GBF source-signal channels from one JSONL sequence.

    Channel 0 is the gaze-target deviation distance (the GBF operator's raw
    signal); channels 1-2 (diff / local mean) are kept for the legacy deep
    track and are ignored by the GBF operator.

    Preference order: the precomputed ``deviation_px_after_calibrate`` field,
    else the nearest-target distance from the calibrated gaze point.

    ``deviation_field`` overrides the source field (e.g.
    ``deviation_px_before_calibrate`` for the TF-asymmetry sensitivity). When
    set, frames missing the field are SKIPPED and counted in
    ``stats["missing_deviation_frames"]`` — never silently fallen back to the
    after-calibrate field, which would contaminate the sensitivity.
    """
    distances: list[float] = []
    for record in records:
        if deviation_field is not None:
            try:
                distances.append(float(record.get(deviation_field)))
            except (TypeError, ValueError):
                if stats is not None:
                    stats["missing_deviation_frames"] = stats.get("missing_deviation_frames", 0) + 1
            continue
        deviation = record.get("deviation_px_after_calibrate")
        if deviation is not None:
            try:
                distances.append(float(deviation))
                continue
            except (TypeError, ValueError):
                pass
        gaze_points = parse_points(record.get("gaze_screen_tf_calibrate_xy_px"))
        if not gaze_points:
            gaze_points = parse_points(record.get("gaze_screen_xy_px"))
        if not gaze_points:
            distances.append(0.0)
            continue
        gaze_xy = np.asarray(gaze_points[0], dtype=np.float32)
        target = record.get("target_centers_xy_px") if task_type == "hard" else record.get("target_xy_px")
        distances.append(nearest_target_distance(gaze_xy, target))

    if not distances:
        return np.zeros((0, 3), dtype=np.float32)
    drift = np.asarray(distances, dtype=np.float32)
    if per_sample_norm:
        lo, hi = float(drift.min()), float(drift.max())
        drift = ((drift - lo) / (hi - lo + 1e-8)).astype(np.float32)
    diff = np.diff(drift, prepend=drift[:1])
    local_mean = sliding_mean(drift, local_mean_size)
    return np.stack([drift, diff.astype(np.float32), local_mean], axis=-1)


# Backward-compatible alias: legacy/ (deep track) and supplementary/ still
# import the old ADF-era name. New GBF code should use ``compute_gbf_features``.
compute_adf_features = compute_gbf_features


def average_landmarks(records: list[dict], landmark_dim: int = 70) -> np.ndarray:
    """Average landmarks after normalizing every frame to a fixed vector size.

    Some detectors emit fewer landmarks on low-confidence frames. Those frames
    are still usable: existing coordinates are copied, missing tail dimensions
    are padded with zeros, and completely invalid frames are skipped.
    """
    frames: list[np.ndarray] = []
    for record in records:
        points = parse_points(record.get("RetinaFace_landmarks"))
        if not points:
            continue
        vector = np.asarray(points, dtype=np.float32).reshape(-1)
        if vector.size == 0:
            continue
        normalized = np.zeros(landmark_dim, dtype=np.float32)
        copy_len = min(vector.size, landmark_dim)
        normalized[:copy_len] = vector[:copy_len]
        frames.append(normalized)
    if not frames:
        return np.zeros(landmark_dim, dtype=np.float32)
    return np.mean(np.stack(frames, axis=0), axis=0).astype(np.float32)

