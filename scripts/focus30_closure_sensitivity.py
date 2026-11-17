#!/usr/bin/env python
"""T11b — Per-window NO-EYE-CLOSURE sensitivity (supervisor 20261016, D4).

Resolves the "valid_ratio == 1.00 but closures rise in low focus" contradiction by
ALIGNING the per-frame eye-openness signal (outputs/hongmo_eye_metrics/signals/*.npz)
to the per-frame gaze-deviation series (frame_deviations.npz), flagging closed-eye
frames, and re-computing the operator's time-domain core (sigma/IQR) with closures
removed. If the low-focus sigma/IQR rise SURVIVES closure removal, it is a genuine
focus-instability effect, not a blink/closure measurement artifact.

Closure definition and the +-1 video/JSONL frame-offset rule live in
``src/analysis/focus_closure.py`` (validated: corr ~0.98 vs upstream perclos_50).

Sensitivity variants (per-subject delta = median(low) - median(high)):
    baseline_allframe   sigma over ALL frames, ALL windows       (reproduces ~+75-85 px)
    openframe           sigma over OPEN frames only, ALL windows (PRIMARY)
    strict_noclosure    sigma over windows with closure_frac == 0
    lowclosure_lt5pct   sigma over windows with closure_frac < 0.05

Inputs : --signals-dir, --results-dir (frame_deviations.npz), --include-subjects
Outputs: closure_window_features.csv, closure_sensitivity_per_subject.csv,
         closure_summary.json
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

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_closure as fc  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402

VARIANTS = {
    "baseline_allframe": ("sigma_allframe", None),
    "openframe": ("sigma_openframe", None),
    "strict_noclosure": ("sigma_allframe", "no_closure_window"),
    "lowclosure_lt5pct": ("sigma_allframe", "low_closure_window"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Per-window no-eye-closure sensitivity (sigma/IQR with closures removed)")
    p.add_argument("--signals-dir", type=str, default="outputs/hongmo_eye_metrics/signals")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 gate); default = full sample")
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/closure_sensitivity")
    return p.parse_args()


def unit_from_path(path: str) -> str:
    return os.path.basename(path).replace("__training_video.npz", "")


def state_of_unit(unit: str) -> str:
    return fc.FATIGUE if unit.endswith("_sleepy") else fc.ALERT


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.results_dir) / "frame_deviations.npz"
    if not npz_path.exists():
        raise SystemExit(f"missing {npz_path}; run extract_gamma_params.py first")
    with np.load(npz_path) as z:
        frame_store = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    included = fo.load_subject_inclusion(args.include_subjects) if args.include_subjects else None

    sig_paths = sorted(glob.glob(str(Path(args.signals_dir) / "*.npz")))
    if not sig_paths:
        raise SystemExit(f"no signals/*.npz under {args.signals_dir}")

    # ---- pass 1: load eye closure + drift, choose the +-1 frame offset ----
    units, pairs = [], []
    for p in sig_paths:
        unit = unit_from_path(p)
        subj = unit.split("_")[0]
        if included is not None and subj not in included:
            continue
        st_key = f"{subj}_{unit.split('_')[1]}_{state_of_unit(unit)}"
        if st_key not in frame_store:
            continue
        z = np.load(p)
        occ, closed, ear_ref = fc.eye_occlusion(z["ear_r"], z["ear_l"], z["iris_d_ref"], z["eye_w_ref"])
        drift = frame_store[st_key]
        units.append({"unit": unit, "subj": subj, "task": unit.split("_")[1],
                      "state": state_of_unit(unit), "drift": drift, "closed": closed})
        if closed.size == drift.size + 1:
            pairs.append((drift, closed))
    offset, offset_sep = fc.select_offset(pairs)
    print(f"Units: {len(units)} | frame offset chosen = {offset} "
          f"(closed-open dev separation: o0={offset_sep[0]:.1f}px, o1={offset_sep[1]:.1f}px)")

    # ---- closure-definition validation vs upstream perclos_50 ----
    seg_csv = Path(args.signals_dir).parent / "eye_metrics_by_segment.csv"
    val = None
    if seg_csv.exists():
        seg = pd.read_csv(seg_csv).set_index("unit")
        mine = [float(u["closed"].mean()) for u in units if u["unit"] in seg.index]
        ref = [float(seg.loc[u["unit"], "perclos_50"]) for u in units if u["unit"] in seg.index]
        if len(mine) > 3:
            val = {"corr_vs_perclos50": float(np.corrcoef(mine, ref)[0, 1]),
                   "mae_vs_perclos50": float(np.mean(np.abs(np.array(mine) - np.array(ref)))),
                   "n_segments": len(mine)}
            print(f"Closure-definition validation vs upstream perclos_50: "
                  f"corr={val['corr_vs_perclos50']:.3f} mae={val['mae_vs_perclos50']:.3f}")

    # ---- pass 2: per-window closure-aware features ----
    all_rows = []
    for u in units:
        all_rows += fc.window_closure_rows(u["drift"], u["closed"], offset, u["subj"], u["task"],
                                           u["state"], args.window, args.stride)
    win = pd.DataFrame(all_rows)
    win.to_csv(out / "closure_window_features.csv", index=False, float_format="%.6g")
    print(f"Windows: {len(win)} | subjects {win.subject_id.nunique()} | "
          f"closure-free windows {int(win.no_closure_window.sum())} ({win.no_closure_window.mean()*100:.1f}%)")

    # ---- per-subject deltas + group tests across variants ----
    frames, summary_variants = [], {}
    for name, (col, wf) in VARIANTS.items():
        d = fc.per_subject_delta(win, col, wf)
        d.insert(0, "variant", name)
        frames.append(d)
        n_pos = int((d["delta"] > 0).sum()); n = int(d["delta"].notna().sum())
        gp = fc.group_permutation_p(win, col, wf, args.n_perm, args.seed)
        summary_variants[name] = {
            "group_delta_median_of_subject_deltas": float(d["delta"].median()),
            "group_delta_mean": float(d["delta"].mean()),
            "n_subjects_delta_positive": n_pos, "n_subjects": n,
            "sign_test_p": fc.sign_test_p(n_pos, n),
            "window_permutation_group_delta": gp["group_delta"],
            "window_permutation_p": gp["p_one_tailed"],
        }
        print(f"  [{name:>19s}] group Δ={d['delta'].median():+8.2f}px | Δ>0 {n_pos}/{n} "
              f"| sign p={summary_variants[name]['sign_test_p']:.2e} | perm p={gp['p_one_tailed']:.1e}")
    per_subj = pd.concat(frames, ignore_index=True)
    per_subj.to_csv(out / "closure_sensitivity_per_subject.csv", index=False, float_format="%.6g")

    # ---- closed vs open deviation separation (the contradiction mechanism) ----
    seps = []
    for u in units:
        c = u["closed"][offset:offset + u["drift"].size]
        if c.sum() >= 5 and (~c).sum() >= 5:
            seps.append(float(u["drift"][c].mean() - u["drift"][~c].mean()))

    summary = {
        "config": vars(args), "frame_offset": offset, "offset_separation_px": offset_sep,
        "occ_threshold": fc.OCC_THRESHOLD, "low_closure_frac": fc.LOW_CLOSURE_FRAC,
        "closure_definition": ("occ=clip(1-ear/ear_ref,0,1); ear=mean(ear_r,ear_l); "
                               "ear_ref=mean(iris_d_ref/eye_w_ref); closed=occ>=0.5 "
                               "(validated vs upstream perclos_50, corr~0.98)"),
        "closure_validation_vs_upstream": val,
        "n_units": len(units), "n_windows": int(len(win)),
        "closure_free_window_frac": float(win.no_closure_window.mean()),
        "mean_closure_frac_by_state": win.groupby("state")["closure_frac"].mean().to_dict(),
        "closed_minus_open_deviation_px": float(np.mean(seps)) if seps else float("nan"),
        "variants": summary_variants,
        "note": ("逐窗无闭眼敏感性：对齐逐帧 EAR→occlusion，闭眼帧使视频注视估计跳变"
                 "（closed_minus_open_deviation_px）。若 openframe / lowclosure / strict 变体 Δσ 仍>0 "
                 "且显著，则 σ/IQR 抬升不是闭眼伪迹。openframe 为主变体（全部窗、仅睁眼帧入统计）；"
                 "strict_noclosure 因完全无闭眼的窗占比低而功效有限，方向一致即支持结论。"
                 "±1 帧偏移由 closed-open 偏差差数据驱动选择，两偏移均报告。"),
    }
    (out / "closure_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                              encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
