#!/usr/bin/env python
"""T13 (P1) — Time-course of destabilisation within a segment (plan 20260920).

Is the low-focus destabilisation CUMULATIVE (σ grows with time-on-task) or
VOLATILE (σ jumps around)? For every segment, slide the operator window
(W=256/S=128), compute σ per window, and fit a linear slope of σ vs time-on-
task. Compare high- vs low-focus slopes and the within-segment σ variability.

Input  : --results-dir/frame_deviations.npz   (30 Hz native per-segment drift)
Outputs: timecourse_slopes.csv, timecourse_summary.json, figures/ (median trajectory)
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T13 within-segment time-course of σ")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/timecourse")
    p.add_argument("--include-subjects", type=str, default=None)
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def segment_trajectory(drift: np.ndarray, window_size: int, stride: int, fps: float):
    """(time_s, sigma) per window for one segment."""
    t, sig = [], []
    for start in sliding_window_starts(len(drift), window_size, stride):
        w = drift[start : start + window_size]
        w = w[np.isfinite(w)]
        if w.size < window_size // 2:
            continue
        t.append((start + window_size / 2) / fps)
        sig.append(float(np.std(w, ddof=1)))
    return np.asarray(t), np.asarray(sig)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); (out / "figures").mkdir(parents=True, exist_ok=True)
    npz = Path(args.results_dir) / "frame_deviations.npz"
    if not npz.exists():
        raise SystemExit(f"missing {npz}; run extract_gamma_params.py first")
    with np.load(npz) as z:
        store = {k: np.asarray(z[k], float) for k in z.files}

    include = None
    if args.include_subjects and Path(args.include_subjects).exists():
        include = set(fo.load_subject_inclusion(args.include_subjects) or [])

    rows = []
    traj_by_state = {"alert": [], "fatigue": []}
    for key, drift in store.items():
        parts = key.split("_", 2)
        if len(parts) != 3:
            continue
        subj, task, state = parts
        if state not in ("alert", "fatigue"):
            continue
        if include is not None and str(subj).zfill(2) not in include:
            continue
        t, sig = segment_trajectory(drift, args.window_size, args.stride, args.fps)
        if t.size < 4:
            continue
        slope, intercept, r, p, se = sps.linregress(t, sig)
        rows.append({"subject_id": subj, "task_type": task, "state": state,
                     "sigma_slope_px_per_s": float(slope), "sigma_intercept": float(intercept),
                     "r_time": float(r), "p_time": float(p),
                     "sigma_mean": float(sig.mean()), "sigma_std_within": float(sig.std(ddof=1)),
                     "sigma_cv_within": float(sig.std(ddof=1) / sig.mean()) if sig.mean() > 0 else np.nan,
                     "n_windows": int(t.size)})
        # normalised trajectory (sigma / first-window sigma) for group median plot
        if sig[0] > 0:
            traj_by_state[state].append(np.interp(np.linspace(0, 1, 50), np.linspace(0, 1, t.size), sig / sig[0]))

    df = pd.DataFrame(rows)
    df.to_csv(out / "timecourse_slopes.csv", index=False, float_format="%.6g")

    # group comparison: slope and within-segment volatility, high vs low focus
    summary = {"config": vars(args), "n_segments": int(len(df))}
    for metric in ("sigma_slope_px_per_s", "sigma_cv_within"):
        hi = df.loc[df.state == "alert", metric].to_numpy(float)
        lo = df.loc[df.state == "fatigue", metric].to_numpy(float)
        hi, lo = hi[np.isfinite(hi)], lo[np.isfinite(lo)]
        try:
            _, p = sps.mannwhitneyu(lo, hi, alternative="two-sided")
        except ValueError:
            p = float("nan")
        summary[metric] = {"high_median": float(np.median(hi)) if hi.size else float("nan"),
                           "low_median": float(np.median(lo)) if lo.size else float("nan"),
                           "p_mannwhitney": float(p)}
        print(f"  {metric}: high median {summary[metric]['high_median']:.4g} | "
              f"low median {summary[metric]['low_median']:.4g} | p={p:.3g}")

    # per-subject paired slope (low - high), averaged across tasks
    piv = df.groupby(["subject_id", "state"])["sigma_slope_px_per_s"].mean().unstack()
    if "alert" in piv and "fatigue" in piv:
        d = (piv["fatigue"] - piv["alert"]).dropna()
        summary["per_subject_slope_delta"] = {"median": float(d.median()),
                                              "n_positive": int((d > 0).sum()), "n": int(d.size)}
        print(f"  per-subject slope Δ(low-high): median {d.median():.4g}, {int((d>0).sum())}/{d.size} positive")

    summary["interpretation"] = (
        "斜率>0 且低专注更陡 → 失稳随任务时间累积（cumulative）；"
        "sigma_cv_within 高 → 忽好忽坏（volatile）。两者共同刻画时间进程，仅描述、不作因果。")
    (out / "timecourse_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # median normalised trajectory figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(3.5, 2.8))
        x = np.linspace(0, 1, 50)
        for st, color, lab in (("alert", "#2E86AB", "High focus"), ("fatigue", "#A23B72", "Low focus")):
            arr = np.asarray(traj_by_state[st])
            if arr.size:
                ax.plot(x, np.median(arr, axis=0), color=color, lw=1.2, label=lab)
        ax.set_xlabel("Normalised time-on-task"); ax.set_ylabel("σ / σ(first window)")
        ax.legend(fontsize=6.5); fig.tight_layout()
        fig.savefig(out / "figures" / "fig_timecourse_trajectory.pdf")
        fig.savefig(out / "figures" / "fig_timecourse_trajectory.png", dpi=300)
        plt.close(fig)
    except Exception as exc:
        print(f"  [fig warn] {exc}")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
