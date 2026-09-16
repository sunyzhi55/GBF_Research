#!/usr/bin/env python
"""Generate a tiny MOCK GAIPAT dataset for pipeline testing.

File naming matches data/gaipat_dataset.py:
    {subject}_{task}_{step}_{event}_{block}_{label}.jsonl
  label 1 = focused (alert), 0 = distracted (fatigue)
Each trial contains 256 frames with a ``deviation_cm`` field.

Usage:
  python scripts/make_mock_gaipat.py --output-dir D:/tmp/mock_gaipat --n-subjects 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate mock GAIPAT JSONL data")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--n-subjects", type=int, default=8)
    ap.add_argument("--trials-per-condition", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.output_dir)
    n_files = 0
    for si in range(args.n_subjects):
        subject = str(5530000 + si)
        k_off = rng.normal(0.0, 0.05)
        th_off = rng.normal(0.0, 0.4)
        for event in ("release", "grasp"):
            for label, state in ((1, "alert"), (0, "fatigue")):
                k = (2.6 if state == "alert" else 1.5) + k_off
                theta = (0.9 if state == "alert" else 3.2) + (th_off if state == "fatigue" else th_off * 0.3)
                for trial in range(args.trials_per_condition):
                    frames = []
                    for i in range(256):
                        dev = rng.gamma(k, theta)
                        frames.append(
                            {
                                "timestamp": round(i / 30.0, 3),
                                "frame_idx": i,
                                "deviation_cm": round(float(max(dev, 0.05)), 3),
                            }
                        )
                    path = (
                        out / event / f"{subject}_house_4_{event}_21_{trial}_{label}.jsonl"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("w", encoding="utf-8") as fh:
                        for rec in frames:
                            fh.write(json.dumps(rec) + "\n")
                    n_files += 1
    print(f"mock GAIPAT written: {n_files} files under {out.resolve()}")


if __name__ == "__main__":
    main()
