#!/usr/bin/env python
"""Generate schema-identical MOCK FatigueGuard data for pipeline testing.

The real FatigueGuard data lives on the analysis server; this generator
produces a small dataset with the exact same JSONL schema and file-naming
convention so that the whole core-experiment pipeline can be smoke-tested
end-to-end on any machine.

Synthetic ground truth (designed to reproduce the paper's expected
qualitative pattern):
  * gaze-target deviation: Alert ~ Gamma(k≈3.0, θ≈5 px)  (narrow & tall),
    Fatigue ~ Gamma(k≈1.4, θ≈42 px) (wide & flat), with small
    subject-specific offsets and slight within-session drift;
  * facial landmarks: 35 synthetic points = subject-specific affine
    layout (large idiosyncratic offsets) + tiny state effect + noise,
    so the facial channel is NOT state-separable (negative control).

Usage:
  python scripts/make_mock_fatigueguard.py --output-dir D:/tmp/mock_fg --n-subjects 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def base_face(n_points: int = 35) -> np.ndarray:
    """A deterministic 'neutral face' layout on a 640x480 virtual image."""
    rng = np.random.default_rng(123)
    t = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    face = np.stack([320 + 120 * np.cos(t), 240 + 150 * np.sin(t)], axis=1)
    face += rng.normal(0, 3, size=face.shape)  # fixed per-generator layout
    return face


def make_sequence(
    rng: np.random.Generator,
    n_frames: int,
    state: str,
    task: str,
    k: float,
    theta: float,
    face_base: np.ndarray,
    subj_scale: np.ndarray,
    subj_shift: np.ndarray,
    drift_slope: float,
    state_shift: np.ndarray | None = None,
    screen_size=(2560, 1440),
) -> list[dict]:
    frames = []
    # Gamma-distributed deviations; fatigue gets a slow rightward drift
    shape = k if state == "alert" else k
    scale = theta
    dev = rng.gamma(shape, scale, size=n_frames)
    if state == "fatigue":
        dev += np.linspace(0, drift_slope * n_frames, n_frames)  # minutes-on-task effect
    dev = np.clip(dev, 0.5, None)

    target = np.array([screen_size[0] * 0.5, screen_size[1] * 0.5])
    targets2 = [target, np.array([screen_size[0] * 0.3, screen_size[1] * 0.6])]

    # idiosyncratic facial state change (random per subject-state), tiny
    shift2d = state_shift if state_shift is not None else np.zeros(2)
    for i in range(n_frames):
        ang = rng.uniform(0, 2 * np.pi)
        gaze = target + dev[i] * np.array([np.cos(ang), np.sin(ang)])
        face = (face_base * subj_scale[None, :] + subj_shift[None, :]
                + shift2d[None, :]
                + rng.normal(0, 1.2, size=face_base.shape))
        rec = {
            "timestamp": round(i / 30.0, 3),
            "frame_idx": i,
            "deviation_px_before_calibrate": round(float(dev[i]), 2),
            "gaze_screen_tf_calibrate_xy_px": [round(float(gaze[0]), 1), round(float(gaze[1]), 1)],
            "facial_landmark_35": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in face],
            "confidence": round(float(rng.uniform(0.9, 1.0)), 3),
        }
        if task == "easy":
            rec["target_xy_px"] = [int(target[0]), int(target[1])]
        else:
            rec["target_centers_xy_px"] = [[int(p[0]), int(p[1])] for p in targets2]
        frames.append(rec)
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate mock FatigueGuard JSONL data")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--n-subjects", type=int, default=20)
    ap.add_argument("--frames", type=int, default=1400, help="frames per sequence")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    face_base = base_face()

    n_files = 0
    for si in range(args.n_subjects):
        subject = f"{si + 1:02d}"
        # idiosyncratic facial geometry (large inter-individual offsets)
        subj_scale = rng.normal(1.0, 0.08, size=2)
        subj_shift = rng.normal(0, 60.0, size=2)
        # small subject-specific Gamma offsets (individual differences,
        # kept well below the CV<5% compactness threshold as the paper
        # anticipates for the static task)
        k_off = rng.normal(0.0, 0.03)
        th_off = rng.normal(0.0, 0.25)
        for task in ("easy", "hard"):
            for label, state in (("alert", "alert"), ("sleep", "fatigue")):
                k = (3.0 if state == "alert" else 1.4) + k_off
                theta = (5.0 if state == "alert" else 42.0) + (th_off if state == "fatigue" else th_off * 0.4)
                # idiosyncratic facial state change: random direction per
                # subject (fatigue-related facial changes are individual,
                # NOT coherent across participants) and small relative to
                # inter-individual geometry -> negative control must fail
                state_shift = rng.normal(0, 3.0, size=2)
                slope = rng.uniform(0.0, 0.003) if state == "fatigue" else 0.0
                frames = make_sequence(
                    rng, args.frames, state, task, k, theta,
                    face_base, subj_scale, subj_shift, slope,
                    state_shift=state_shift,
                )
                path = out / f"{subject}_{task}_{label}.jsonl"
                with path.open("w", encoding="utf-8") as fh:
                    for rec in frames:
                        fh.write(json.dumps(rec) + "\n")
                n_files += 1
    print(f"mock dataset written: {n_files} files under {out.resolve()}")


if __name__ == "__main__":
    main()
