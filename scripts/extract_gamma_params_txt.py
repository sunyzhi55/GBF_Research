#!/usr/bin/env python
"""Experiment 1 — Gamma parameter table for the plain-text calibration dataset.

Adapts the NEW input format::

    <root>/
    ├── 01_easy_alert/all_errors.txt     <- one gaze-target deviation per line
    ├── 01_easy_sleepy/all_errors.txt
    ├── 01_hard_alert/all_errors.txt
    └── 01_hard_sleepy/all_errors.txt

Only ``all_errors.txt`` is read; every other file in the condition
directories (calibrated_results.txt, error_after.txt, ...) is ignored.

The output is schema-identical to ``extract_gamma_params.py``
(``gamma_params_table.csv`` + ``frame_deviations.npz`` + checkpoint
histograms), so Experiments 2 & 3 run unchanged::

    python scripts/extract_gamma_params_txt.py \
        --data-root ~/autodl-tmp/shenxy/XDU/Dataset/Cali_result_20_shijie_2 \
        --output-dir outputs/core_experiment_txt/extraction

    python scripts/verify_h1_h2_core.py \
        --results-dir outputs/core_experiment_txt/extraction \
        --output-dir outputs/core_experiment_txt

Note: this format has no facial landmarks, so the negative-control
channel is not extracted here (the facial evidence from the JSONL
dataset still applies; the verify script skips the channel gracefully).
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
    fit_windows_for_drift,
)
from analysis.txt_adapter import (  # noqa: E402
    DEFAULT_ERROR_FILENAME,
    discover_error_txt_sequences,
    read_error_series,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Experiment 1 (txt adapter): per-window Gamma table from all_errors.txt directories"
    )
    p.add_argument("--data-root", type=str, default="/root/autodl-tmp/shenxy/XDU/Dataset/Cali_result_20_shijie_2",
                   help="Root containing {subject}_{task}_{state}/ directories")
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment_txt/extraction")
    p.add_argument("--filename", type=str, default=DEFAULT_ERROR_FILENAME,
                   help="Deviation series file name inside each condition directory")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--per-sample-norm", action="store_true",
                   help="Fit Gamma on per-sample min-max normalised deviations (sensitivity analysis)")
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

    sequences = discover_error_txt_sequences(data_root, filename=args.filename)
    if not sequences:
        raise SystemExit(
            f"no condition directories with {args.filename} found under {data_root}; "
            "expected layout: <root>/{subject}_{easy|hard}_{alert|sleep|sleepy}/all_errors.txt"
        )

    subjects = sorted({s.subject_id for s in sequences})
    print(f"Data root      : {data_root}")
    print(f"Conditions     : {len(sequences)} across {len(subjects)} subjects")
    print(f"Window/stride  : {args.window_size}/{args.stride}")
    print(f"Gamma scale    : {'per-sample min-max normalised' if args.per_sample_norm else 'raw (file units)'}")

    records_out: list[dict] = []
    drift_records: list[tuple[str, str, str, np.ndarray]] = []
    frame_store: dict[str, np.ndarray] = {}
    n_dropped_short = 0
    total_lines = 0
    total_dropped_lines = 0
    total_multitoken_lines = 0
    min_len_seen = float("inf")
    max_len_seen = 0

    from tqdm import tqdm

    for seq in tqdm(sequences, desc="conditions", unit="seq"):
        read = read_error_series(seq.error_file)
        total_lines += read.n_lines
        total_dropped_lines += read.n_dropped_lines
        total_multitoken_lines += read.n_multitoken_lines
        values = read.values
        if values.size < args.window_size:
            n_dropped_short += 1
            print(f"  [skip] {seq.dir_path.name}: {values.size} valid values < window_size {args.window_size}")
            continue
        min_len_seen = min(min_len_seen, values.size)
        max_len_seen = max(max_len_seen, values.size)

        drift = values.astype(np.float64)
        if args.per_sample_norm:
            lo, hi = float(drift.min()), float(drift.max())
            drift = (drift - lo) / (hi - lo + 1e-8)

        key = f"{seq.subject_id}_{seq.task_type}_{seq.state}"
        records_out.extend(
            r.to_dict()
            for r in fit_windows_for_drift(
                drift, seq.subject_id, seq.task_type, seq.state,
                seq_name=seq.error_file.parent.name,
                window_size=args.window_size,
                stride=args.stride,
                eps=args.eps,
            )
        )
        frame_store[key] = drift.astype(np.float32)
        # per-frame series for the AGGREGATED fit (each value counted once,
        # no window concatenation/overlap — supervisor revision 20260830)
        drift_records.append((seq.subject_id, seq.task_type, seq.state, drift))

    if not records_out:
        raise SystemExit("no windows extracted — check window size and data")

    df = pd.DataFrame.from_records(records_out)
    df.to_csv(out_dir / "gamma_params_table.csv", index=False, float_format="%.6f")

    # ---- AGGREGATED Gamma table (supervisor revision 20260830) ----
    agg_rows = build_aggregated_rows(drift_records, eps=args.eps)
    agg_df = pd.DataFrame.from_records(agg_rows)
    agg_df.to_csv(out_dir / "gamma_params_aggregated.csv", index=False, float_format="%.6f")

    np.savez_compressed(out_dir / "frame_deviations.npz", **frame_store)

    n_nan = int(df["k_hat"].isna().sum())
    all_agg = agg_df[agg_df["task_mode"] == "all"]
    summary = {
        "data_root": str(data_root),
        "format": "txt_adapter (all_errors.txt, one deviation per line)",
        "error_filename": args.filename,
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
        "n_lines_total": int(total_lines),
        "n_dropped_lines_total": int(total_dropped_lines),
        "n_multitoken_lines_total": int(total_multitoken_lines),
        "sequence_length_min_max": [int(min_len_seen), int(max_len_seen)],
        "state_counts": {k: int(v) for k, v in df["state"].value_counts().items()},
        "task_counts": {k: int(v) for k, v in df["task_type"].value_counts().items()},
        "ks_stat_median": float(df["ks_stat"].median()),
        "ks_p_median": float(df["ks_p"].median()),
        "facial_pca": {"available": False},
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
        for task in ("easy", "hard"):
            fatigue_key = f"{subj}_{task}_fatigue"
            alert_key = f"{subj}_{task}_alert"
            if fatigue_key not in frame_store or alert_key not in frame_store:
                continue
            fname = f"checkpoint_{subj}_{task}.png"
            checkpoint_histogram(subj, task, frame_store[alert_key], frame_store[fatigue_key], ckpt_dir / fname)
            ckpt_meta.append({"subject": subj, "task": task, "figure": fname})
            print(f"  [checkpoint] {fname}")
    if ckpt_meta:
        (ckpt_dir / "checkpoint_index.json").write_text(
            json.dumps(ckpt_meta, indent=2), encoding="utf-8"
        )

    print(f"\nOutputs written to: {out_dir.resolve()}")
    if total_dropped_lines:
        print(f"NOTE: {total_dropped_lines} unparseable lines were skipped ({total_dropped_lines/total_lines:.3%} of {total_lines}).")
    if total_multitoken_lines:
        print(f"NOTE: {total_multitoken_lines} multi-token lines were parsed by their first numeric token.")
    if n_nan:
        print(f"NOTE: {n_nan} windows ({n_nan/len(df):.2%}) had unusable Gamma fits (NaN) and will be excluded downstream.")
    print("\nNext step:")
    print(f"  python scripts/verify_h1_h2_core.py --results-dir {out_dir} --output-dir {out_dir.parent}")


if __name__ == "__main__":
    main()
