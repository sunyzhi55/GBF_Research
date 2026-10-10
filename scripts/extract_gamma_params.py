#!/usr/bin/env python
"""Experiment 1 — Extract the per-window Gamma parameter table.

核心实验方案 步骤一 / do-thing.md 实验一:

  For the FatigueGuard dataset (20 participants), slide windows
  (W=256, S=128) over every sequence, fit a Gamma distribution by MLE to
  each window's gaze-target deviation sequence, and write one large table:

      [subject_id, task_type, state, window_idx, k_hat, theta_hat, ...]

  In the same pass we also export window-level facial-appearance features
  reduced to their first two PCA dimensions — the input of the negative
  control in Experiment 3 (Level 4) — plus frame-level raw deviations for
  the checkpoint histograms and Fig 1.

Checkpoint (do-thing.md): after the run, histograms of 2 random
participants are rendered; Alert should look "narrow & tall" and Fatigue
"wide & flat".

Usage:
  python scripts/extract_gamma_params.py --data-root /path/to/FatigueGuardData
  python scripts/extract_gamma_params.py --data-root ... --stride 64 --seed 7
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

from analysis.figures import checkpoint_histogram  # noqa: E402
from analysis.gamma_window import (  # noqa: E402
    DEFAULT_EPS,
    build_aggregated_rows,
    extract_facial_window_features,
    extract_sequence_windows,
)
from data.io import discover_sequences, iter_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 1: per-window Gamma parameter extraction")
    p.add_argument("--data-root", type=str, default="/root/autodl-tmp/shenxy/XDU/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate", help="FatigueGuard data directory (.jsonl files)")
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--local-mean-size", type=int, default=16)
    p.add_argument("--per-sample-norm", action="store_true",
                   help="Fit Gamma on per-sample min-max normalised drift instead of raw px (sensitivity analysis)")
    p.add_argument("--min-confidence", type=float, default=None)
    p.add_argument("--landmark-dim", type=int, default=70, help="Flattened facial landmark dimension (35 pts x 2)")
    p.add_argument("--eps", type=float, default=DEFAULT_EPS)
    p.add_argument("--n-checkpoint-subjects", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    data_root = Path(args.data_root)
    if not data_root.exists():
        raise SystemExit(f"data root does not exist: {data_root}")

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)

    sequences = discover_sequences(data_root)
    sequences = [s for s in sequences if s.path.exists()]
    if not sequences:
        raise SystemExit(f"no *.jsonl sequences found under {data_root}")

    subjects = sorted({s.subject_id for s in sequences})
    print(f"Data root      : {data_root}")
    print(f"Sequences      : {len(sequences)} across {len(subjects)} subjects")
    print(f"Window/stride  : {args.window_size}/{args.stride}")
    print(f"Gamma scale    : {'per-sample min-max normalised' if args.per_sample_norm else 'raw pixels'}")

    from tqdm import tqdm

    records_out: list[dict] = []
    facial_rows: list[dict] = []
    facial_feature_blocks: list[np.ndarray] = []
    drift_records: list[tuple[str, str, str, np.ndarray]] = []
    frame_store: dict[str, np.ndarray] = {}
    facial_available = True
    n_dropped_short = 0

    for seq in tqdm(sequences, desc="sequences", unit="seq"):
        records = list(iter_jsonl(seq.path))
        if args.min_confidence is not None:
            records = [r for r in records if float(r.get("confidence", 1.0)) >= args.min_confidence]
        if len(records) < args.window_size:
            n_dropped_short += 1
            continue

        gamma_rows, drift = extract_sequence_windows(
            seq,
            records,
            window_size=args.window_size,
            stride=args.stride,
            local_mean_size=args.local_mean_size,
            per_sample_norm=args.per_sample_norm,
            eps=args.eps,
        )
        records_out.extend(r.to_dict() for r in gamma_rows)
        state = "alert" if seq.label == 0 else "fatigue"
        key = f"{seq.subject_id}_{seq.task_type}_{state}"
        frame_store[key] = drift.astype(np.float32)
        # per-frame series for the AGGREGATED fit (each frame counted once,
        # no window concatenation/overlap — supervisor revision 20260830)
        drift_records.append((seq.subject_id, seq.task_type, state, drift))

        if facial_available:
            feats = extract_facial_window_features(
                records,
                window_size=args.window_size,
                stride=args.stride,
                landmark_dim=args.landmark_dim,
            )
            if feats.shape[0] == 0:
                facial_available = False
                print("  [warn] no facial landmarks found — disabling negative-control extraction")
            else:
                for row_i, start in enumerate(range(0, len(records) - args.window_size + 1, args.stride)):
                    facial_rows.append(
                        {
                            "subject_id": seq.subject_id,
                            "task_type": seq.task_type,
                            "state": state,
                            "window_idx": row_i,
                            "window_start": start,
                            "seq_name": seq.path.name,
                            "pc1": float("nan"),
                            "pc2": float("nan"),
                        }
                    )
                # stash features for PCA after the loop
                facial_feature_blocks.append(feats)

    if not records_out:
        raise SystemExit("no windows extracted — check window size and data")

    df = pd.DataFrame.from_records(records_out)
    df.to_csv(out_dir / "gamma_params_table.csv", index=False, float_format="%.6f")

    # ---- AGGREGATED Gamma table (supervisor revision 20260830) ----
    # fitting unit = one subject's full state data, each raw frame pooled
    # exactly once (no sliding-window concatenation/overlap)
    agg_rows = build_aggregated_rows(drift_records, eps=args.eps)
    agg_df = pd.DataFrame.from_records(agg_rows)
    agg_df.to_csv(out_dir / "gamma_params_aggregated.csv", index=False, float_format="%.6f")
    print(f"\n[aggregated] gamma_params_aggregated.csv: {len(agg_df)} rows "
          f"(20 subjects x 2 states x task modes)")

    # ---- facial PCA (fit pooled across subjects & states, unsupervised) ----
    pca_info: dict = {"available": False}
    if facial_available and facial_feature_blocks:
        from sklearn.decomposition import PCA

        face_mat = np.concatenate(facial_feature_blocks, axis=0).astype(np.float64)
        if face_mat.shape[0] >= 3 and face_mat.shape[1] >= 2:
            pca = PCA(n_components=2, random_state=args.seed)
            proj = pca.fit_transform(face_mat)
            fdf = pd.DataFrame.from_records(facial_rows)
            if len(fdf) == len(proj):
                fdf["pc1"] = proj[:, 0]
                fdf["pc2"] = proj[:, 1]
                fdf.to_csv(out_dir / "facial_pca_window_features.csv", index=False, float_format="%.6f")
                pca_info = {
                    "available": True,
                    "n_windows": int(len(proj)),
                    "input_dim": int(face_mat.shape[1]),
                    "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
                }
            else:
                print("  [warn] facial feature block mismatch; skipping PCA export")

    np.savez_compressed(out_dir / "frame_deviations.npz", **frame_store)

    # ---- summary ----
    n_nan = int(df["k_hat"].isna().sum())
    all_agg = agg_df[agg_df["task_mode"] == "all"]
    summary = {
        "data_root": str(data_root),
        "n_sequences_used": int(len(sequences) - n_dropped_short),
        "n_sequences_dropped_short": int(n_dropped_short),
        "n_subjects": len(subjects),
        "subjects": subjects,
        "window_size": args.window_size,
        "stride": args.stride,
        "per_sample_norm": bool(args.per_sample_norm),
        "n_windows_total": int(len(df)),
        "n_windows_nan_fit": n_nan,
        "nan_fraction": float(n_nan / len(df)),
        "state_counts": {k: int(v) for k, v in df["state"].value_counts().items()},
        "task_counts": {k: int(v) for k, v in df["task_type"].value_counts().items()},
        "ks_stat_median": float(df["ks_stat"].median()),
        "ks_p_median": float(df["ks_p"].median()),
        "facial_pca": pca_info,
        "aggregated": {
            "n_rows": int(len(agg_df)),
            "n_rows_primary_all": int(len(all_agg)),
            "sample_count_min_max_all": [
                int(all_agg["sample_count"].min()), int(all_agg["sample_count"].max())
            ] if len(all_agg) else [],
            "ks_p_median": float(agg_df["ks_p"].median()),
        },
        "seed": args.seed,
    }
    (out_dir / "extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Extraction summary ===")
    for k, v in summary.items():
        if k not in {"subjects"}:
            print(f"  {k}: {v}")

    # ---- aggregated checkpoint (supervisor 20260830: sample_count 与 k̂ 三秒快照) ----
    if len(all_agg):
        print("\n=== Aggregated checkpoint (primary: task_mode=all, 每被试每状态全量拟合) ===")
        print(f"  sample_count 范围: {all_agg['sample_count'].min()} ~ {all_agg['sample_count'].max()} (应 > 20,000)")
        pivot = all_agg.pivot(index="subject_id", columns="state", values=["k_hat", "theta_hat"])
        print("  per-subject k̂ (alert -> fatigue):")
        for subj, row in pivot["k_hat"].iterrows():
            print(f"    {subj}: {row.get('alert', float('nan')):.3f} -> {row.get('fatigue', float('nan')):.3f}")
        k_a = all_agg[all_agg["state"] == "alert"]["k_hat"]
        k_f = all_agg[all_agg["state"] == "fatigue"]["k_hat"]
        t_a = all_agg[all_agg["state"] == "alert"]["theta_hat"]
        t_f = all_agg[all_agg["state"] == "fatigue"]["theta_hat"]
        print(f"  group means: k {k_a.mean():.3f} -> {k_f.mean():.3f} | theta {t_a.mean():.3f} -> {t_f.mean():.3f}")

    # ---- checkpoint histograms (do-thing.md 实验一检查点) ----
    rng = np.random.default_rng(args.seed)
    ckpt_subjects = rng.choice(subjects, size=min(args.n_checkpoint_subjects, len(subjects)), replace=False)
    ckpt_meta = []
    for subj in ckpt_subjects:
        keys = [k for k in frame_store if k.startswith(f"{subj}_")]
        for key in keys:
            _, task, state = key.split("_", 2)
            if state != "fatigue":
                continue
            alert_key = f"{subj}_{task}_alert"
            if alert_key not in frame_store:
                continue
            fname = f"checkpoint_{subj}_{task}.png"
            checkpoint_histogram(subj, task, frame_store[alert_key], frame_store[key], ckpt_dir / fname)
            ckpt_meta.append({"subject": subj, "task": task, "figure": fname})
            print(f"  [checkpoint] {fname}")
    if ckpt_meta:
        (ckpt_dir / "checkpoint_index.json").write_text(
            json.dumps(ckpt_meta, indent=2), encoding="utf-8"
        )
    print(f"\nOutputs written to: {out_dir.resolve()}")
    if n_nan:
        print(f"NOTE: {n_nan} windows ({n_nan/len(df):.2%}) had unusable Gamma fits (NaN) and will be excluded downstream.")


if __name__ == "__main__":
    main()
