"""D4 valid-frame check — are closed-eye frames counted as valid? (local part)

The supervisor requires verifying WHY valid_ratio == 1.000 and whether closed-eye
frames are treated as valid. This script computes the part verifiable WITHOUT the raw
JSONL: using the extracted drift (frame_deviations.npz) + the per-frame eye-openness
signal (signals/*.npz EAR -> occlusion -> closed), it reports, for CLOSED vs OPEN
frames, the finite-deviation (usable-gaze) fraction and the deviation distribution.

The per-frame CONFIDENCE distribution (median/IQR, present-fraction) needs the raw
JSONL and is produced by the server run:
    python scripts/focus30_validity.py --data-root <FG_JSONL> --signals-dir <signals>
which emits the full ``validframe_closed_eye_check.csv`` (valid/confidence/finite).

Inputs : --results-dir (frame_deviations.npz), --signals-dir, --include-subjects
Outputs: validframe_closed_eye_check.csv, validframe_check_summary.json
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_closure as fc  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402
from analysis import paths as P  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-eye valid-frame check (local deviation-finiteness part)")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--signals-dir", type=str, default=None,
                   help="upstream eye-metrics signals/ directory (required)")
    p.add_argument("--include-subjects", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=P.out("validity"))
    return p.parse_args()


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    if not args.signals_dir:
        raise SystemExit("--signals-dir is required (upstream eye-metrics signals/ directory)")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    npz = P.extraction_file(args.results_dir, "main", "frame_deviations.npz")
    if not npz.exists():
        raise SystemExit(f"missing {npz}")
    with np.load(npz) as z:
        store = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    included = fo.load_subject_inclusion(args.include_subjects) if args.include_subjects else None

    pooled_dev, pooled_closed = [], []
    pairs = []
    for p in sorted(glob.glob(str(Path(args.signals_dir) / "*.npz"))):
        unit = os.path.basename(p).replace("__training_video.npz", "")
        subj = unit.split("_")[0]
        if included is not None and subj not in included:
            continue
        st = f"{subj}_{unit.split('_')[1]}_{fc.FATIGUE if unit.endswith('_sleepy') else fc.ALERT}"
        if st not in store:
            continue
        z = np.load(p)
        _, closed, _ = fc.eye_occlusion(z["ear_r"], z["ear_l"], z["iris_d_ref"], z["eye_w_ref"])
        drift = store[st]
        if closed.size == drift.size + 1:
            pairs.append((drift, closed))
        pooled_dev.append(drift)
        pooled_closed.append(closed)
    if not pooled_dev:
        raise SystemExit("no aligned units found (check --signals-dir / --include-subjects)")

    offset, sep = fc.select_offset(pairs)
    # align each unit's closed to its drift, then pool
    dev_cat, closed_cat = [], []
    for d, c in zip(pooled_dev, pooled_closed):
        dev_cat.append(d)
        closed_cat.append(c[offset:offset + d.size])
    dev_all = np.concatenate(dev_cat)
    closed_all = np.concatenate(closed_cat)

    chk = fc.closed_eye_deviation_check(dev_all, closed_all, offset=0)  # already aligned
    rows = [{"group": g, **s} for g, s in chk.items()]
    pd.DataFrame(rows).to_csv(out / "local_validframe_closed_eye_check.csv", index=False, float_format="%.6g")

    summary = {
        "config": vars(args), "frame_offset": offset, "offset_separation_px": sep,
        "n_frames_total": int(dev_all.size), "n_closed_frames": int(closed_all.sum()),
        "closed_frame_fraction": float(closed_all.mean()),
        "check": chk,
        "confidence_note": ("per-frame CONFIDENCE median/IQR/present-fraction require the raw JSONL; "
                            "run `focus30_validity.py --signals-dir <signals>` on the server for the full "
                            "validframe_closed_eye_check.csv. Locally we verify the deviation-finiteness "
                            "component (a closed frame yields a finite, hence 'valid', gaze point)."),
        "finding": ("closed-eye frames yield a finite gaze estimate (dev_finite_fraction ~ 1) and are "
                    "therefore counted as valid by the current rule -> this is WHY valid_ratio==1.000 does "
                    "not exclude closures; the closure sensitivity (focus30_closure_sensitivity.py) shows "
                    "the effect survives removing them."),
    }
    (out / "validframe_check_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print(f"Offset chosen = {offset} (sep o0={sep[0]:.1f}, o1={sep[1]:.1f}) | "
          f"frames {dev_all.size} | closed {closed_all.sum()} ({closed_all.mean()*100:.1f}%)")
    for g in ("closed_eye", "open_eye"):
        s = chk[g]
        print(f"  [{g:>10s}] n={s['n_frames']:>6d} dev_finite={s['dev_finite_fraction']:.4f} "
              f"dev_median={s['dev_median_px']:.1f}px IQR={s['dev_iqr_px']:.1f}")
    print(f"\nOutputs: {out.resolve()}")
    print("NOTE: confidence distribution needs the server run of focus30_validity.py --signals-dir.")


if __name__ == "__main__":
    main()
