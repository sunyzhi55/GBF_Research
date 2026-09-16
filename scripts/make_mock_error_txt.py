#!/usr/bin/env python
"""Generate a MOCK plain-text calibration dataset (new input format).

Directory layout mirrors Cali_result-style data::

    <out>/
    ├── 01_easy_alert/all_errors.txt
    ├── 01_easy_sleepy/all_errors.txt
    ├── 01_hard_alert/all_errors.txt
    └── 01_hard_sleepy/all_errors.txt

Ground truth follows the paper's expected qualitative pattern: Alert
~ Gamma(k≈3.0, θ≈5) narrow & tall, Fatigue ~ Gamma(k≈1.4, θ≈42) wide &
flat, with small subject-specific offsets (kept well below the CV<5%
threshold). A few dirty lines (text/blank) are sprinkled in to exercise
the lenient parser.

Usage:
  python scripts/make_mock_error_txt.py --output-dir D:/tmp/mock_txt --n-subjects 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate mock all_errors.txt dataset")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--n-subjects", type=int, default=20)
    ap.add_argument("--frames", type=int, default=1400, help="values per all_errors.txt")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.output_dir)
    n_files = 0
    for si in range(args.n_subjects):
        subject = f"{si + 1:02d}"
        k_off = rng.normal(0.0, 0.03)
        th_off = rng.normal(0.0, 0.25)
        for task in ("easy", "hard"):
            for label, state in (("alert", "alert"), ("sleepy", "fatigue")):
                k = (3.0 if state == "alert" else 1.4) + k_off
                theta = (5.0 if state == "alert" else 42.0) + (th_off if state == "fatigue" else th_off * 0.4)
                values = rng.gamma(k, theta, size=args.frames)
                lines = [f"{v:.3f}" for v in values]
                # dirty lines to exercise the lenient parser
                lines.insert(17, "not_a_number")
                lines.insert(400, "")
                d = out / f"{subject}_{task}_{label}"
                d.mkdir(parents=True, exist_ok=True)
                # decoy files that must be ignored by the adapter
                (d / "calibrated_results.txt").write_text("decoy\n", encoding="utf-8")
                (d / "average_error.txt").write_text("decoy\n", encoding="utf-8")
                (d / "all_errors.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                n_files += 1
    print(f"mock txt dataset written: {n_files} condition directories under {out.resolve()}")


if __name__ == "__main__":
    main()
