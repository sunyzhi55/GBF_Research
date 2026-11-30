"""T1/T4/T6 — Materialise the cross-subject focus-fingerprint OPERATOR features.

Builds the unified per-window fingerprint table (time σ/IQR/θ/k + frequency
abs/frac + D_alert abs/norm) defined in configs/focus_operator.yaml, for both
the n=19 main analysis (state-manipulation passers) and the n=20 full sample
(sensitivity). Downstream compactness (T2), ablation (T3), permutation (T5) and
boundary (T8) all read these tables, so the operator is defined ONCE here.

Inputs : --results-dir/gamma_params_table.csv   (W=256/S=128 time-domain)
         --results-dir/frame_deviations.npz     (30 Hz native per-segment drift)
         --include-csv  state_manipulation/included_subjects.csv  (n=19)
Outputs: --output-dir/operator_features_n19.csv
         --output-dir/operator_features_n20.csv
         --output-dir/operator_build_summary.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_operator as fo  # noqa: E402
from analysis import paths as P  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the focus-fingerprint operator feature tables (n19 + n20)")
    p.add_argument("--results-dir", type=str, default=P.out("extraction"))
    p.add_argument("--config", type=str, default="configs/focus_operator.yaml")
    p.add_argument("--include-csv", type=str,
                   default=f"{P.out('gate')}/included_subjects.csv",
                   help="included_subjects.csv for the n=19 main analysis")
    p.add_argument("--prefix", type=str, default="main", choices=["main", "before"],
                   help="which extraction run to read (main_ or before_ files)")
    p.add_argument("--out-prefix", type=str, default="",
                   help="filename prefix for the tables (e.g. tf_before_); must not duplicate the stem")
    p.add_argument("--output-dir", type=str, default=P.out("operator"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = fo.load_operator_config(args.config)
    if args.out_prefix.endswith("operator_") or args.out_prefix.endswith("operator"):
        # ``operator_features_n19.csv`` already starts with "operator_": a prefix
        # like "tf_before_operator_" would produce tf_before_operator_operator_...
        raise SystemExit(
            f"--out-prefix {args.out_prefix!r} duplicates the file stem "
            f"(would write {args.out_prefix}operator_features_n19.csv).\n"
            f"  Use a prefix that does not end with 'operator', e.g. 'tf_before_'.")
    gamma_path = P.extraction_file(args.results_dir, args.prefix, "gamma_params_table.csv")
    npz_path = P.extraction_file(args.results_dir, args.prefix, "frame_deviations.npz")
    if not gamma_path.exists() or not npz_path.exists():
        raise SystemExit(f"missing {gamma_path} or {npz_path}; run `gbf.py extract --prefix {args.prefix}` first\n"
                         f"  {P.extraction_listing(args.results_dir)}")

    include_csv = Path(args.include_csv)
    included = fo.load_subject_inclusion(include_csv)
    if included is None:
        print(f"[warn] {include_csv} not found — n=19 table will equal the full sample")

    print(f"Operator: window={cfg['window']['size']}/{cfg['window']['stride']} fps={cfg['window']['fps']} "
          f"| D_alert K={cfg['d_alert']['k']} | bands={list(cfg['bands'])}")

    summary = {"config": cfg, "include_csv": str(include_csv), "n_included": (len(included) if included else None)}

    # ---- n=20 full sample ----
    feat20 = fo.build_operator_features(gamma_path, npz_path, cfg, include_subjects=None, seed=args.seed)
    feat20.to_csv(out / f"{args.out_prefix}operator_features_n20.csv", index=False, float_format="%.6g")
    print(f"[n20] {len(feat20)} windows | {feat20.subject_id.nunique()} subjects | "
          f"groups={fo.available_groups(feat20)}")

    # ---- n=19 main analysis ----
    if included is not None:
        feat19 = fo.build_operator_features(gamma_path, npz_path, cfg, include_subjects=included, seed=args.seed)
        feat19.to_csv(out / f"{args.out_prefix}operator_features_n19.csv", index=False, float_format="%.6g")
        excluded = sorted(set(feat20.subject_id) - set(feat19.subject_id))
        print(f"[n19] {len(feat19)} windows | {feat19.subject_id.nunique()} subjects | excluded={excluded}")
        summary.update({"n20_windows": int(len(feat20)), "n19_windows": int(len(feat19)),
                        "n19_subjects": sorted(feat19.subject_id.unique().tolist()),
                        "excluded_subjects": excluded})
    else:
        summary.update({"n20_windows": int(len(feat20))})

    # ---- quick sanity: feature group completeness + D_alert abs vs norm ----
    cols = {g: fo.feature_columns(feat20, [g]) for g in fo.available_groups(feat20)}
    summary["feature_columns"] = cols
    if {"d_alert_abs", "d_alert_norm"} <= set(feat20.columns):
        for v in ("abs", "norm"):
            col = f"d_alert_{v}"
            hi = feat20.loc[feat20.state == "alert", col].median()
            lo = feat20.loc[feat20.state == "fatigue", col].median()
            summary[f"d_alert_{v}_median_high_low"] = [float(hi), float(lo)]
            print(f"  D_alert_{v}: high median {hi:.3f} -> low {lo:.3f}")

    (out / f"{args.out_prefix}operator_build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
