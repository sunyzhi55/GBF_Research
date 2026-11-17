#!/usr/bin/env python
"""§12.1 Video gaze-estimation validity verification (20260914 plan).

Three measurement-boundary quantities, computed best-effort from the raw
JSONL fields (no separate ground-truth calibration file required):

  1. 有效追踪帧占比  valid_ratio = frames with confidence >= thr AND a finite
     calibrated gaze / deviation. Individual inclusion criterion >= 80 %
     (plan §12.1); report the whole-sample mean and range.
  2. 校准 RMSE 代理   RMS of `deviation_px_after_calibrate` over valid frames
     (the residual of the per-subject geometric calibration network). Falls
     back to `deviation_px_before_calibrate`, then to the distance between
     `gaze_screen_tf_calibrate_xy_px` and the target. This is a PROXY, not an
     EyeLink-style held-out calibration RMSE — labelled as such in the output.
  3. 分半信度    split each segment into first/second half, compute σ, IQR and
     LF (0.1-0.5 Hz) absolute power on each half, then Spearman-Brown
     corrected correlation across segments (measurement reliability).

Input  : --data-root  (FatigueGuard JSONL tree, {subj}_{easy|hard}_{alert|sleep|sleepy}.jsonl)
Outputs: <output-dir>/{validity_by_condition.csv, validity_summary.json,
         split_half_reliability.csv}

NOTE: valid_ratio is a HEAD-STILLNESS / tracking-yield gauge, NOT proof the
measurement is correct (upstream README L6). The real quality evidence is the
upstream iris-geometry gauges; this script reports the gaze-side validity.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_freq as ff  # noqa: E402
from analysis import focus_closure as fc  # noqa: E402
from analysis.focus_stats import split_half_reliability  # noqa: E402
from data.features import nearest_target_distance  # noqa: E402
from data.io import discover_sequences, iter_jsonl, parse_points  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§12.1 video gaze-estimation validity (valid frames / calibration RMSE proxy / split-half reliability)")
    p.add_argument("--data-root", type=str, required=True, help="FatigueGuard JSONL tree")
    p.add_argument("--output-dir", type=str, default="outputs/focus30/validity")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--min-confidence", type=float, default=0.5)
    p.add_argument("--valid-ratio-threshold", type=float, default=0.80)
    p.add_argument("--nperseg", type=int, default=1024, help="Welch window for split-half LF power")
    p.add_argument("--task-modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--include-subjects", type=str, default=None,
                   help="optional included_subjects.csv (n=19 main analysis); full sample if omitted")
    p.add_argument("--signals-dir", type=str, default=None,
                   help="hongmo_eye_metrics/signals (per-frame EAR); enables the closed-eye "
                        "valid-frame check (valid/confidence/finite split by closed vs open)")
    p.add_argument("--frame-offset", type=int, default=0,
                   help="video->JSONL frame alignment offset for the closed-eye check "
                        "(0 or 1; 0 matches focus30_closure_sensitivity's data-driven choice)")
    return p.parse_args()


def frame_arrays(records: list[dict], task_type: str, min_conf: float):
    """Extract per-frame confidence, deviation (after/before calibrate), validity."""
    conf, dev_after, dev_before, valid = [], [], [], []
    for rec in records:
        c = rec.get("confidence", None)
        try:
            c = float(c) if c is not None else np.nan
        except (TypeError, ValueError):
            c = np.nan
        conf.append(c)

        da = rec.get("deviation_px_after_calibrate")
        db = rec.get("deviation_px_before_calibrate")
        try:
            da = float(da) if da is not None else np.nan
        except (TypeError, ValueError):
            da = np.nan
        try:
            db = float(db) if db is not None else np.nan
        except (TypeError, ValueError):
            db = np.nan
        # fallback: distance from calibrated gaze to target
        if not np.isfinite(da):
            gaze = parse_points(rec.get("gaze_screen_tf_calibrate_xy_px")) or parse_points(rec.get("gaze_screen_xy_px"))
            target = rec.get("target_centers_xy_px") if task_type == "hard" else rec.get("target_xy_px")
            if gaze and target is not None:
                try:
                    da = nearest_target_distance(np.asarray(gaze[0]), target)
                except Exception:
                    da = np.nan
        dev_after.append(da)
        dev_before.append(db)

        gaze_ok = bool(parse_points(rec.get("gaze_screen_tf_calibrate_xy_px"))
                       or parse_points(rec.get("gaze_screen_xy_px")))
        dev_ok = np.isfinite(da) or np.isfinite(db)
        conf_ok = (not np.isfinite(c)) or (c >= min_conf)
        valid.append(bool(gaze_ok and dev_ok and conf_ok))

    return (np.asarray(conf, float), np.asarray(dev_after, float),
            np.asarray(dev_before, float), np.asarray(valid, bool))


def sigma_iqr(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return float("nan"), float("nan")
    q25, q75 = np.percentile(x, [25, 75])
    return float(np.std(x, ddof=1)), float(q75 - q25)


def lf_power(x: np.ndarray, fps: float, nperseg: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 32:
        return float("nan")
    freqs, psd = ff.welch_segment_psd(x, fps, nperseg=nperseg)
    return ff.band_abs_power(freqs, psd, *ff.BANDS_30HZ["LF"])


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    root = Path(args.data_root)
    if not root.exists():
        raise SystemExit(f"data root does not exist: {root}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    sequences = [s for s in discover_sequences(root) if s.path.exists()]
    if not sequences:
        raise SystemExit(f"no *.jsonl sequences found under {root}")
    if args.include_subjects:
        inc_path = Path(args.include_subjects)
        if inc_path.exists():
            idf = pd.read_csv(inc_path, dtype=str)
            col = "id" if "id" in idf.columns else ("subject_id" if "subject_id" in idf.columns else idf.columns[0])
            ids = idf[col].astype(str).str.zfill(2)
            if "included_in_main" in idf.columns:
                ids = ids[idf["included_in_main"].astype(str).str.lower().isin(["true", "1", "yes"])]
            keep = set(ids.tolist())
            before = len(sequences)
            sequences = [s for s in sequences if str(s.subject_id).zfill(2) in keep]
            print(f"Subject inclusion: {before} -> {len(sequences)} sequences (n={len(keep)} subjects)")
        else:
            print(f"[warn] --include-subjects {inc_path} not found — using full sample")
    print(f"Sequences: {len(sequences)} | min-confidence: {args.min_confidence}")

    # closed-eye valid-frame check (needs per-frame EAR from the signals npz)
    sig_map: dict[str, Path] = {}
    if args.signals_dir:
        for sp in Path(args.signals_dir).glob("*.npz"):
            sig_map[sp.name.replace("__training_video.npz", "")] = sp
        print(f"Closed-eye check: {len(sig_map)} signal files | frame-offset {args.frame_offset}")
    ce_conf, ce_dev, ce_valid, ce_closed = [], [], [], []

    rows = []
    # for split-half: per (task_mode) collect (half1, half2) of each metric
    split_acc: dict[str, dict[str, list]] = {
        m: {"sigma": ([], []), "iqr": ([], []), "lf_power": ([], [])} for m in args.task_modes
    }
    for seq in sequences:
        records = list(iter_jsonl(seq.path))
        if not records:
            continue
        state = "alert" if seq.label == 0 else "fatigue"
        conf, dev_a, dev_b, valid = frame_arrays(records, seq.task_type, args.min_confidence)
        n_total = len(records)
        n_valid = int(valid.sum())
        valid_ratio = n_valid / n_total if n_total else float("nan")

        # calibration RMSE proxy on valid frames (prefer after-calibrate residual)
        dev_use = np.where(np.isfinite(dev_a), dev_a, dev_b)
        dev_valid = dev_use[valid & np.isfinite(dev_use)]

        # closed-eye valid-frame check: align this unit's EAR-closed flag to its frames
        if sig_map:
            unit = f"{str(seq.subject_id).zfill(2)}_{seq.task_type}_{'alert' if state == 'alert' else 'sleepy'}"
            sp = sig_map.get(unit)
            if sp is not None:
                z = np.load(sp)
                _, closed, _ = fc.eye_occlusion(z["ear_r"], z["ear_l"], z["iris_d_ref"], z["eye_w_ref"])
                L = valid.size
                c = closed[args.frame_offset:args.frame_offset + L]
                if c.size == L:
                    ce_conf.append(conf); ce_dev.append(dev_use)
                    ce_valid.append(valid); ce_closed.append(c)
        rmse_src = "deviation_px_after_calibrate" if np.isfinite(dev_a[valid]).any() else "deviation_px_before_calibrate/fallback"
        calib_rmse = float(np.sqrt(np.mean(dev_valid ** 2))) if dev_valid.size else float("nan")

        sig, iqr = sigma_iqr(dev_use[valid])
        lf = lf_power(dev_use[valid], args.fps, args.nperseg)

        rows.append({
            "subject_id": seq.subject_id, "task_type": seq.task_type, "state": state,
            "seq_name": seq.path.name, "n_frames": n_total, "n_valid": n_valid,
            "valid_ratio": valid_ratio, "mean_confidence": float(np.nanmean(conf)) if conf.size else float("nan"),
            "calib_rmse_px": calib_rmse, "rmse_source": rmse_src,
            "sigma_px": sig, "iqr_px": iqr, "lf_abs_power": lf,
        })

        # split-half on the valid deviation series
        dv = dev_use[valid]
        dv = dv[np.isfinite(dv)]
        if dv.size >= 64:
            h = dv.size // 2
            halves = [(dv[:h], dv[h:])]
            for mode in args.task_modes:
                if mode not in ("all", "both") and seq.task_type != mode:
                    continue
                for metric, fn in (("sigma", lambda x: sigma_iqr(x)[0]),
                                   ("iqr", lambda x: sigma_iqr(x)[1]),
                                   ("lf_power", lambda x: lf_power(x, args.fps, args.nperseg))):
                    v1 = fn(halves[0][0]); v2 = fn(halves[0][1])
                    if np.isfinite(v1) and np.isfinite(v2):
                        split_acc[mode][metric][0].append(v1)
                        split_acc[mode][metric][1].append(v2)

    df = pd.DataFrame(rows)
    df.to_csv(out / "validity_by_condition.csv", index=False, float_format="%.6g")

    # ---- closed-eye valid-frame check (D4): pooled across aligned sequences ----
    closed_eye_validity = None
    if ce_conf:
        conf_all = np.concatenate(ce_conf); dev_all = np.concatenate(ce_dev)
        valid_all = np.concatenate(ce_valid); closed_all = np.concatenate(ce_closed)
        closed_eye_validity = fc.closed_eye_validity_check(conf_all, dev_all, valid_all, closed_all, offset=0)
        ce_rows = [{"group": g, **s} for g, s in closed_eye_validity.items() if g != "_diagnostic"]
        pd.DataFrame(ce_rows).to_csv(out / "validframe_closed_eye_check.csv", index=False, float_format="%.6g")
        print("\n=== closed-eye valid-frame check (D4) ===")
        for g in ("closed_eye", "open_eye"):
            s = closed_eye_validity[g]
            print(f"  [{g:>10s}] n={s['n_frames']:>7d} valid={s['valid_fraction']:.4f} "
                  f"conf_present={s['conf_present_fraction']:.3f} conf_med={s['conf_median']:.3f} "
                  f"IQR={s['conf_iqr']:.3f} dev_finite={s['dev_finite_fraction']:.4f}")
        d = closed_eye_validity["_diagnostic"]
        print(f"  [why valid=1.000] missing_conf_fraction={d['missing_confidence_fraction']:.3f} | "
              f"valid_frames_passing_conf_only_because_missing={d['valid_frames_passing_conf_only_because_missing']}")

    # split-half reliability table
    rel_rows = []
    for mode in args.task_modes:
        for metric in ("sigma", "iqr", "lf_power"):
            a, b = split_acc[mode][metric]
            r = split_half_reliability(np.asarray(a), np.asarray(b))
            r.update({"task_mode": mode, "metric": metric})
            rel_rows.append(r)
    if rel_rows:
        pd.DataFrame(rel_rows).to_csv(out / "split_half_reliability.csv", index=False, float_format="%.6g")

    # per-subject valid ratio + inclusion
    per_subj = df.groupby("subject_id")["valid_ratio"].mean()
    included = per_subj[per_subj >= args.valid_ratio_threshold].index.tolist()
    summary = {
        "config": vars(args),
        "n_sequences": len(df),
        "n_subjects": int(df["subject_id"].nunique()),
        "valid_ratio_group_mean": float(per_subj.mean()),
        "valid_ratio_group_min": float(per_subj.min()),
        "valid_ratio_group_max": float(per_subj.max()),
        "valid_ratio_threshold": args.valid_ratio_threshold,
        "n_included_ge_threshold": len(included),
        "included_subjects": included,
        "excluded_subjects": [s for s in per_subj.index if s not in included],
        "calib_rmse_px_median": float(df["calib_rmse_px"].median()),
        "calib_rmse_px_range": [float(df["calib_rmse_px"].min()), float(df["calib_rmse_px"].max())],
        "calib_rmse_is_proxy": True,
        "rmse_note": "RMS of post-calibration deviation; a measurement-boundary proxy, NOT an EyeLink-style held-out calibration RMSE.",
        "split_half_reliability": rel_rows,
        "closed_eye_validity": closed_eye_validity,
    }
    (out / "validity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print(f"\nvalid_ratio: mean {summary['valid_ratio_group_mean']:.3f} "
          f"(range {summary['valid_ratio_group_min']:.3f}-{summary['valid_ratio_group_max']:.3f})")
    print(f"inclusion (>= {args.valid_ratio_threshold:.0%}): {len(included)}/{summary['n_subjects']} subjects")
    print(f"calib RMSE proxy: median {summary['calib_rmse_px_median']:.2f} px "
          f"(range {summary['calib_rmse_px_range'][0]:.2f}-{summary['calib_rmse_px_range'][1]:.2f})")
    for r in rel_rows:
        if r["task_mode"] == "all":
            print(f"  split-half {r['metric']:>9s}: Spearman-Brown {r['spearman_brown']:.3f} "
                  f"(pearson r={r['pearson_r']:.3f}, n={r['n']})")
    print(f"\nOutputs written to: {out.resolve()}")
    print("论文定位：测量边界（§12.1）。有效帧 <80% 或 RMSE 过大 → 结论降为探索性，非核心主张降级。")


if __name__ == "__main__":
    main()
