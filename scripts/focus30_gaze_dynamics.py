#!/usr/bin/env python
"""T12 (P1) — Gaze dynamics: fixation duration, switch rate, eye velocity.

The plan asks whether these add cross-subject discriminative INCREMENT beyond
σ/IQR/θ. Computed per operator window (W=256/S=128) from the raw JSONL gaze +
target stream, so the output merges 1:1 with operator_features by
(subject, task, state, window_idx).

Metrics (velocity-threshold fixation parsing, Salvucci-style):
  eye_vel_med / eye_vel_p95 : per-frame gaze speed (px/s) median / 95th pct
  fixation_dur_med          : median duration (s) of runs with speed < --v-thresh
  switch_rate               : fixation events per minute (saccade/switch proxy)

Input  : --data-root (FatigueGuard JSONL); optional --features (operator table)
Outputs: gaze_dynamics_features.csv, gaze_dynamics_tests.csv,
         gaze_dynamics_increment.json (if --features given)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_operator as fo  # noqa: E402
from analysis.gamma_window import sliding_window_starts  # noqa: E402
from data.io import discover_sequences, iter_jsonl, parse_points  # noqa: E402

METRICS = ["eye_vel_med", "eye_vel_p95", "fixation_dur_med", "switch_rate"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T12 gaze dynamics (fixation/switch/velocity)")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/dynamics")
    p.add_argument("--features", type=str, default=None, help="operator_features CSV for the increment check")
    p.add_argument("--include-subjects", type=str, default=None)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--v-thresh", type=float, default=60.0, help="fixation speed threshold (px/s)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def gaze_positions(records: list[dict]) -> np.ndarray:
    out = np.full((len(records), 2), np.nan)
    for i, rec in enumerate(records):
        pts = parse_points(rec.get("gaze_screen_tf_calibrate_xy_px")) or parse_points(rec.get("gaze_screen_xy_px"))
        if pts and len(pts[0]) >= 2:
            out[i, 0], out[i, 1] = pts[0][0], pts[0][1]
    return out


def frame_speed(gaze: np.ndarray, fps: float) -> np.ndarray:
    """Per-frame gaze speed (px/s); first frame and invalid transitions -> NaN."""
    d = np.diff(gaze, axis=0)
    seg = np.linalg.norm(d, axis=1)
    speed = np.concatenate([[np.nan], seg * fps])
    bad = ~np.isfinite(gaze[:-1]).all(axis=1) | ~np.isfinite(gaze[1:]).all(axis=1)
    speed[1:][bad] = np.nan
    return speed


def window_dynamics(speed: np.ndarray, start: int, wsize: int, fps: float, v_thresh: float) -> dict:
    sp = speed[start : start + wsize]
    sp = sp[np.isfinite(sp)]
    if sp.size < 8:
        return {m: np.nan for m in METRICS}
    fix = sp < v_thresh
    # fixation runs
    runs, cur = [], 0
    for f in fix:
        if f:
            cur += 1
        elif cur > 0:
            runs.append(cur); cur = 0
    if cur > 0:
        runs.append(cur)
    dur = np.asarray(runs, float) / fps if runs else np.array([])
    minutes = wsize / fps / 60.0
    return {
        "eye_vel_med": float(np.median(sp)),
        "eye_vel_p95": float(np.percentile(sp, 95)),
        "fixation_dur_med": float(np.median(dur)) if dur.size else np.nan,
        "switch_rate": float(len(runs) / minutes) if minutes > 0 else np.nan,
    }


def loso_acc(X, y, subjects, seed=42):
    from sklearn.svm import SVC
    subjects = np.asarray(subjects); yt, yp = [], []
    for s in sorted(set(subjects.tolist())):
        te = subjects == s; tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0); sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit((X[tr] - mu) / sd, y[tr])
        yt.extend(y[te].tolist()); yp.extend(clf.predict((X[te] - mu) / sd).tolist())
    yt, yp = np.asarray(yt), np.asarray(yp)
    return float((yt == yp).mean()) if yt.size else float("nan")


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    root = Path(args.data_root)
    if not root.exists():
        raise SystemExit(f"data root does not exist: {root}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    include = set(fo.load_subject_inclusion(args.include_subjects)) if args.include_subjects and \
        Path(args.include_subjects).exists() else None

    rows = []
    for seq in [s for s in discover_sequences(root) if s.path.exists()]:
        if include is not None and str(seq.subject_id).zfill(2) not in include:
            continue
        records = list(iter_jsonl(seq.path))
        if len(records) < args.window_size:
            continue
        gaze = gaze_positions(records)
        if not np.isfinite(gaze).any():
            continue
        speed = frame_speed(gaze, args.fps)
        state = "alert" if seq.label == 0 else "fatigue"
        for wi, start in enumerate(sliding_window_starts(len(records), args.window_size, args.stride)):
            dyn = window_dynamics(speed, start, args.window_size, args.fps, args.v_thresh)
            rows.append({"subject_id": seq.subject_id, "task_type": seq.task_type, "state": state,
                         "window_idx": wi, "window_start": start, **dyn})

    if not rows:
        raise SystemExit("no dynamics windows extracted (gaze fields present?)")
    dyn = pd.DataFrame(rows)
    dyn.to_csv(out / "gaze_dynamics_features.csv", index=False, float_format="%.6g")
    print(f"Dynamics: {len(dyn)} windows | {dyn.subject_id.nunique()} subjects")

    # per-subject high vs low paired tests
    test_rows = []
    for m in METRICS:
        hi, lo, subj = [], [], []
        for s, g in dyn.groupby("subject_id"):
            h = g.loc[g.state == "alert", m].median()
            l = g.loc[g.state == "fatigue", m].median()
            if np.isfinite(h) and np.isfinite(l):
                hi.append(h); lo.append(l); subj.append(s)
        hi = np.asarray(hi); lo = np.asarray(lo)
        if hi.size >= 3:
            try:
                _, p = sps.wilcoxon(lo, hi, alternative="two-sided")
            except ValueError:
                p = 1.0
            diff = lo - hi
            dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else np.nan
            test_rows.append({"metric": m, "n": int(hi.size), "high_median": float(np.median(hi)),
                              "low_median": float(np.median(lo)), "delta_median": float(np.median(diff)),
                              "n_up": int((diff > 0).sum()), "n_down": int((diff < 0).sum()),
                              "p_two_sided": float(p), "dz": dz})
            print(f"  [{m:>16s}] high {np.median(hi):.3g} -> low {np.median(lo):.3g} | "
                  f"↑{int((diff>0).sum())}/{hi.size} | p={p:.3g} dz={dz:.2f}")
    pd.DataFrame(test_rows).to_csv(out / "gaze_dynamics_tests.csv", index=False, float_format="%.6g")

    # increment over time-domain features (if operator table given)
    inc = {"computed": False}
    if args.features and Path(args.features).exists():
        op = pd.read_csv(args.features, dtype={"subject_id": str})
        merged = op.merge(dyn, on=["subject_id", "task_type", "state", "window_idx"], how="inner", suffixes=("", "_dyn"))
        tcols = [c for c in fo.FEATURE_GROUPS["time"] if c in merged.columns]
        dcols = [c for c in METRICS if c in merged.columns]
        m = merged.dropna(subset=tcols + dcols)
        if len(m) > 50 and m.state.nunique() == 2 and m.subject_id.nunique() >= 3:
            y = (m.state == fo.FATIGUE).to_numpy(int); s = m.subject_id.to_numpy()
            acc_t = loso_acc(m[tcols].to_numpy(float), y, s, args.seed)
            acc_td = loso_acc(m[tcols + dcols].to_numpy(float), y, s, args.seed)
            inc = {"computed": True, "loso_time_only": acc_t, "loso_time_plus_dynamics": acc_td,
                   "increment": acc_td - acc_t, "n_windows": int(len(m)),
                   "verdict": "dynamics adds increment" if (acc_td - acc_t) > 0.02 else
                              "dynamics adds little/no increment over time-domain"}
            print(f"  [increment] time-only {acc_t*100:.1f}% -> time+dynamics {acc_td*100:.1f}% "
                  f"(Δ{(acc_td-acc_t)*100:+.1f}pp) => {inc['verdict']}")
    (out / "gaze_dynamics_increment.json").write_text(
        json.dumps({"config": vars(args), "tests": test_rows, "increment": inc,
                    "note": "P1：注视时长/切换/速度是否提供超出 σ/IQR/θ 的跨对象增量；有增量→纳入算子定义，无→放补充材料。"},
                   indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
