#!/usr/bin/env python
"""T11 (P1) — Head-movement / blink artifact control (plan 20260920, 补1).

The state-manipulation check showed PERCLOS / blink rate / closure duration all
rise in low focus. Since these can inflate the gaze-estimate deviation, the
plan requires showing they do NOT fully explain the σ/IQR increase.

Approach (subject level, the correct unit):
  1. Δσ = σ_low − σ_high per subject (from the operator features), and
     Δblink / Δperclos / Δclosure from the upstream eye metrics.
  2. Spearman correlation Δσ vs each Δartifact — weak/NS => artifacts do not
     drive the destabilisation.
  3. Sensitivity: among the LOW-artifact-change half (Δblink below median), is
     Δσ still positive? (sign test). If yes, the effect survives artifact control.

Input  : --eye-csv eye_metrics_by_condition.csv ; --features operator_features_n19.csv
         --include-subjects included_subjects.csv (n=19 gate; pass the n20 table
         without it for the full-sample sensitivity run)
Outputs: artifact_control.csv, artifact_summary.json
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
from data.io import load_included_subjects  # noqa: E402

ARTIFACTS = {
    "blink_rate_ge100ms_per_min": "delta_blink",
    "perclos_50": "delta_perclos",
    "closure_dur_per_min_ge500ms_s": "delta_closure",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T11 head-movement/blink artifact control")
    p.add_argument("--eye-csv", type=str, required=True)
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 main-analysis gate); omit for the n=20 sensitivity run")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/artifact_control")
    p.add_argument("--sigma-col", type=str, default="sigma")
    return p.parse_args()


def load_eye(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    df = df.loc[:, ~df.columns.duplicated()]
    df["id"] = df["id"].astype(str).str.zfill(2)
    df["state"] = df["state"].astype(str).str.replace(r"\d+$", "", regex=True).str.lower()
    df["state"] = df["state"].map(lambda s: "fatigue" if s in ("sleepy", "sleep", "fatigue") else "alert")
    df["difficulty"] = df["difficulty"].astype(str).str.lower()
    return df


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    eye_path = Path(args.eye_csv)
    if not eye_path.exists():
        raise SystemExit(f"missing eye CSV: {eye_path}")
    feat = pd.read_csv(args.features, dtype={"subject_id": str})
    ids = load_included_subjects(args.include_subjects)
    if args.include_subjects and ids is None:
        print(f"[warn] --include-subjects {args.include_subjects} unusable — using full sample")
    if ids is not None:
        before = feat["subject_id"].nunique()
        feat = feat[feat["subject_id"].astype(str).str.zfill(2).isin(ids)]
        print(f"Subject inclusion: {before} -> {feat['subject_id'].nunique()} subjects (n=19 gate)")
    eye = load_eye(eye_path)

    # per (subject, task, state) sigma median from operator features
    sig = feat.groupby(["subject_id", "task_type", "state"])[args.sigma_col].median().reset_index()
    sig = sig.rename(columns={"subject_id": "id", "task_type": "difficulty"})
    # average sigma over tasks per (id, state)
    sig_sub = sig.groupby(["id", "state"])[args.sigma_col].mean().unstack()

    # per (id, state) artifact, averaged over difficulty
    art_cols = [c for c in ARTIFACTS if c in eye.columns]
    art_sub = {c: eye.groupby(["id", "state"])[c].mean().unstack() for c in art_cols}

    rows = []
    for sid in sig_sub.index:
        if "alert" not in sig_sub.columns or "fatigue" not in sig_sub.columns:
            continue
        s_hi = sig_sub.loc[sid, "alert"]; s_lo = sig_sub.loc[sid, "fatigue"]
        if not (np.isfinite(s_hi) and np.isfinite(s_lo)):
            continue
        rec = {"id": sid, "sigma_high": float(s_hi), "sigma_low": float(s_lo), "delta_sigma": float(s_lo - s_hi)}
        for c in art_cols:
            a = art_sub[c]
            hi = a.loc[sid, "alert"] if sid in a.index and "alert" in a.columns else np.nan
            lo = a.loc[sid, "fatigue"] if sid in a.index and "fatigue" in a.columns else np.nan
            rec[ARTIFACTS[c]] = float(lo - hi) if (np.isfinite(hi) and np.isfinite(lo)) else np.nan
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "artifact_control.csv", index=False, float_format="%.6g")

    summary = {"n_subjects": int(len(df)), "correlations": {}, "sensitivity": {}}
    dσ = df["delta_sigma"].to_numpy(float)
    print(f"Subjects: {len(df)} | Δσ median {np.nanmedian(dσ):+.2f} | {int(np.nansum(dσ>0))}/{np.isfinite(dσ).sum()} Δσ>0")
    for art in ARTIFACTS.values():
        if art not in df.columns:
            continue
        x = df[art].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(dσ)
        if m.sum() >= 5:
            rho, p = sps.spearmanr(x[m], dσ[m])
            summary["correlations"][art] = {"spearman_rho": float(rho), "p": float(p), "n": int(m.sum())}
            print(f"  Spearman Δσ vs {art}: rho={rho:+.3f} p={p:.3g} (n={int(m.sum())})")
    # sensitivity: within the LOW-artifact-change half of each artifact
    for art in ARTIFACTS.values():
        if art not in df.columns:
            continue
        x = df[art].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(dσ)
        if m.sum() < 6:
            continue
        thr = np.median(x[m])
        low = m & (x <= thr)
        n_pos = int(np.nansum(dσ[low] > 0)); n_low = int(np.isfinite(dσ[low]).sum())
        try:
            p_sign = float(sps.binomtest(n_pos, n_low, 0.5, alternative="greater").pvalue)
        except Exception:
            p_sign = float("nan")
        summary["sensitivity"][art] = {"n": n_low, "n_delta_sigma_positive": n_pos,
                                       "median_delta_sigma": float(np.nanmedian(dσ[low])),
                                       "binom_p_greater": float(p_sign)}
        print(f"  [low-{art} half] Δσ>0 in {n_pos}/{n_low} (median Δσ {np.nanmedian(dσ[low]):+.2f}, binom p={p_sign:.3g})")

    summary["note"] = ("若 Δσ 与各 Δartifact 相关弱/不显著，且低伪迹变化子集内 Δσ 仍多为正，"
                       "则头动/眨眼不能完全解释注视失稳（替代解释排除）。valid_ratio≈1 时无低有效帧片段可剔除，"
                       "故以被试级 Δartifact 相关 + 低伪迹子集敏感性替代逐帧剔除。")
    (out / "artifact_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
