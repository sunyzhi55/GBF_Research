#!/usr/bin/env python
"""Optional — GAIPAT boundary-condition Gamma table (动态任务边界验证).

Produces the same per-window Gamma parameter table as
``extract_gamma_params.py`` but for the GAIPAT public dataset
(dynamic assembly task), so the identical H1/H2 framework can be run to
show that cross-individual convergence weakens when spatial anchoring is
broken (边界条件；do-thing.md 可选加分项).

GAIPAT file naming: {subject}_{task}_{step}_{event}_{block}_{label}.jsonl
  label 1 = focused  -> alert
  label 0 = distracted -> fatigue
Core feature: deviation_cm (gaze-target deviation in cm).

Usage:
  python scripts/extract_gaipat_gamma_params.py --gaipat-root /path/to/GAIPAT_Data
  # then:
  python scripts/verify_h1_h2_core.py --results-dir outputs/core_experiment/extraction
  # (the analysis script auto-detects gaipat_gamma_params_table.csv in the same dir,
  #  or pass --gaipat-table explicitly)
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

from analysis.gamma_window import (  # noqa: E402
    DEFAULT_EPS,
    WindowGammaRecord,
    build_aggregated_rows,
    fit_gamma_mle,
    sliding_window_starts,
    window_iqr,
)
from data.gaipat_dataset import discover_gaipat_sequences  # noqa: E402
from data.io import iter_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optional: GAIPAT boundary-condition Gamma table")
    p.add_argument("--gaipat-root", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--per-sample-norm", action="store_true",
                   help="Fit Gamma on per-sample min-max normalised deviation_cm")
    p.add_argument("--eps", type=float, default=DEFAULT_EPS)
    return p.parse_args()


def gaipat_drift(records: list[dict]) -> np.ndarray:
    return np.array([float(r.get("deviation_cm", 0.0)) for r in records], dtype=np.float64)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    root = Path(args.gaipat_root)
    if not root.exists():
        raise SystemExit(f"GAIPAT root does not exist: {root}")

    sequences = discover_gaipat_sequences(root)
    if not sequences:
        raise SystemExit(f"no GAIPAT *.jsonl sequences found under {root}")
    subjects = sorted({s.subject_id for s in sequences})
    print(f"GAIPAT root : {root}")
    print(f"Sequences   : {len(sequences)} across {len(subjects)} subjects")

    out_rows: list[dict] = []
    drift_records: list[tuple[str, str, str, np.ndarray]] = []
    from tqdm import tqdm

    for seq in tqdm(sequences, desc="gaipat", unit="seq"):
        records = list(iter_jsonl(seq.path))
        drift = gaipat_drift(records)
        if args.per_sample_norm:
            lo, hi = float(drift.min()), float(drift.max())
            drift = (drift - lo) / (hi - lo + 1e-8)
        state = "alert" if seq.label == 1 else "fatigue"  # focused=1 -> alert
        drift_records.append((seq.subject_id, seq.task_type, state, drift))
        for wi, start in enumerate(sliding_window_starts(len(drift), args.window_size, args.stride)):
            window = drift[start : start + args.window_size]
            k, theta, ll, ks_s, ks_p, n_inv = fit_gamma_mle(window, eps=args.eps)
            out_rows.append(
                WindowGammaRecord(
                    subject_id=seq.subject_id,
                    task_type=seq.task_type,
                    state=state,
                    window_idx=wi,
                    window_start=start,
                    seq_name=seq.path.name,
                    n_frames=int(window.size),
                    n_invalid_frames=n_inv,
                    k_hat=k,
                    theta_hat=theta,
                    loglik_mean=ll,
                    ks_stat=ks_s,
                    ks_p=ks_p,
                    mean_dev=float(np.nanmean(window)) if window.size else float("nan"),
                    std_dev=float(np.nanstd(window, ddof=1)) if window.size > 1 else float("nan"),
                    iqr=window_iqr(window),
                ).to_dict()
            )

    if not out_rows:
        raise SystemExit("no GAIPAT windows extracted")

    df = pd.DataFrame.from_records(out_rows)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gaipat_gamma_params_table.csv"
    df.to_csv(out_path, index=False, float_format="%.6f")

    # ---- AGGREGATED Gamma table (supervisor revision 20260830) ----
    agg_rows = build_aggregated_rows(drift_records, eps=args.eps)
    agg_df = pd.DataFrame.from_records(agg_rows)
    agg_path = out_dir / "gaipat_gamma_params_aggregated.csv"
    agg_df.to_csv(agg_path, index=False, float_format="%.6f")

    n_nan = int(df["k_hat"].isna().sum())
    all_agg = agg_df[agg_df["task_mode"] == "all"]
    summary = {
        "gaipat_root": str(root),
        "n_sequences": len(sequences),
        "n_subjects": len(subjects),
        "window_size": args.window_size,
        "stride": args.stride,
        "per_sample_norm": bool(args.per_sample_norm),
        "n_windows_total": int(len(df)),
        "n_windows_nan_fit": n_nan,
        "state_counts": {k: int(v) for k, v in df["state"].value_counts().items()},
        "aggregated": {
            "n_rows": int(len(agg_df)),
            "n_rows_primary_all": int(len(all_agg)),
            "sample_count_min_max_all": [
                int(all_agg["sample_count"].min()), int(all_agg["sample_count"].max())
            ] if len(all_agg) else [],
        },
    }
    (out_dir / "gaipat_extraction_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== GAIPAT extraction summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nTable written to: {out_path.resolve()}")
    print(f"Aggregated table : {agg_path.resolve()}")
    print("Re-run scripts/verify_h1_h2_core.py — the GAIPAT boundary analysis is picked up automatically.")


if __name__ == "__main__":
    main()
