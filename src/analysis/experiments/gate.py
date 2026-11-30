"""§12.2 State-manipulation check via the independent objective channel.

Integrates the UPSTREAM eye-metrics pipeline (PERCLOS / blink rate /
prolonged closure / mean iris occlusion — see upstream_eye_metrics_README.md)
and turns it into the plan's主分析门槛:

  通过 = 每名被试「至少一个独立客观指标同向变化」(低专注 > 高专注)
  通过率 ≥80% → 主分析；60–79% → 降级；<60% → 暂停主分析（任务负荷/时间条件效应）

Strictly follows the upstream README §9 join/synthesis contract:
  * read with id as string, DEDUPE the doubled header column;
  * normalise state (sleepy1/sleepy2 -> sleepy -> low-focus);
  * synthesise the 'all' condition by summing numerators/denominators
    (ratios are NOT additive);
  * use ONLY within-subject paired direction (README L1: absolute PERCLOS is
    not comparable across subjects because of resting-baseline differences).

σ / IQR / θ / LF / MF / D_alert are NEVER used here (plan §12.2). Pupil
diameter is deleted (普通 RGB 不可靠). No EEG -> >=500 ms events are reported
as "prolonged eye closure", NOT "microsleep" (README L5).

Input  : --eye-csv  eye_metrics_by_condition.csv  (one row per id×difficulty×state)
Outputs: <output-dir>/{per_subject_pass.csv, manipulation_stats.csv,
         included_subjects.csv, manipulation_summary.json}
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
from analysis import paths as P  # noqa: E402

# Numerators/denominators needed to synthesise the 'all' condition (README §9.2).
NUM_COLS = ["closed_s_50", "valid_s", "n_blink_ge100ms",
            "closure_dur_ge500ms_s", "n_closure_ge500ms", "long_closed_s_50"]

# Objective indicators: (column used at condition level, how to derive, expected direction)
# direction "+1" means the indicator should INCREASE in low focus.
INDICATORS = [
    ("perclos_50", "perclos", +1),
    ("blink_rate_ge100ms_per_min", "blink", +1),
    ("closure_dur_per_min_ge500ms_s", "closure_dur", +1),
    ("mean_occ", "mean_occ", +1),
]

HIGH, LOW = "alert", "sleepy"  # upstream state labels (high focus / low focus)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§12.2 state-manipulation check (independent objective channel)")
    p.add_argument("--eye-csv", type=str, default="hongmo_results/eye_metrics/eye_metrics_by_condition.csv")
    p.add_argument("--output-dir", type=str, default=P.out("gate"))
    p.add_argument("--conditions", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--pass-threshold-main", type=float, default=0.80)
    p.add_argument("--pass-threshold-downgrade", type=float, default=0.60)
    p.add_argument("--alpha", type=float, default=0.05)
    return p.parse_args()


def load_eye_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"missing eye-metrics CSV: {path}")
    df = pd.read_csv(path, dtype={"id": str})
    # README §6: median_eye_width_px is duplicated in the header; keep the first.
    df = df.loc[:, ~df.columns.duplicated()]
    # README §9.1: id leading zeros + state normalisation (sleepy1/sleepy2 -> sleepy)
    df["id"] = df["id"].astype(str).str.zfill(2)
    df["state"] = df["state"].astype(str).str.replace(r"\d+$", "", regex=True).str.lower()
    df["difficulty"] = df["difficulty"].astype(str).str.lower()
    return df


def synthesise_all(df: pd.DataFrame) -> pd.DataFrame:
    """Build the 'all' condition rows by summing numerators/denominators (README §9.2)."""
    have = [c for c in NUM_COLS if c in df.columns]
    if "valid_s" not in have or len(have) < 2:
        return df.iloc[0:0].copy()
    g = df.groupby(["id", "state"])[have].sum(min_count=1).reset_index()
    g["difficulty"] = "all"
    valid_min = g["valid_s"] / 60.0
    out = g.copy()
    if "closed_s_50" in g:
        out["perclos_50"] = g["closed_s_50"] / g["valid_s"].replace(0, np.nan)
    if "n_blink_ge100ms" in g:
        out["blink_rate_ge100ms_per_min"] = g["n_blink_ge100ms"] / valid_min.replace(0, np.nan)
    if "closure_dur_ge500ms_s" in g:
        out["closure_dur_per_min_ge500ms_s"] = g["closure_dur_ge500ms_s"] / valid_min.replace(0, np.nan)
    # mean_occ is a MEAN column -> weight by valid_s (README §9.2)
    if "mean_occ" in df.columns:
        tmp = (df.assign(_w=df["mean_occ"] * df["valid_s"])
                 .groupby(["id", "state"])
                 .agg(_wsum=("_w", "sum"), _vsum=("valid_s", "sum"))
                 .reset_index())
        tmp["mean_occ"] = tmp["_wsum"] / tmp["_vsum"].replace(0, np.nan)
        out = out.merge(tmp[["id", "state", "mean_occ"]], on=["id", "state"], how="left")
    return out


def condition_frame(df: pd.DataFrame, cond: str) -> pd.DataFrame:
    if cond == "all":
        return synthesise_all(df)
    return df[df["difficulty"] == cond].copy()


def indicator_value(cdf: pd.DataFrame, col: str, kind: str) -> pd.Series:
    """Per (id, state) indicator value, with a fallback if the exact column is absent."""
    if col in cdf.columns:
        return cdf.set_index(["id", "state"])[col]
    # fall back to synthesising from numerators when the rate column is missing
    if kind == "blink" and {"n_blink_ge100ms", "valid_s"} <= set(cdf.columns):
        s = cdf.set_index(["id", "state"])
        return s["n_blink_ge100ms"] / (s["valid_s"] / 60.0).replace(0, np.nan)
    if kind == "closure_dur" and {"closure_dur_ge500ms_s", "valid_s"} <= set(cdf.columns):
        s = cdf.set_index(["id", "state"])
        return s["closure_dur_ge500ms_s"] / (s["valid_s"] / 60.0).replace(0, np.nan)
    if kind == "perclos" and {"closed_s_50", "valid_s"} <= set(cdf.columns):
        s = cdf.set_index(["id", "state"])
        return s["closed_s_50"] / s["valid_s"].replace(0, np.nan)
    return pd.Series(dtype=float, name=col)


def paired_wilcoxon(high: np.ndarray, low: np.ndarray) -> dict:
    h = np.asarray(high, float); l = np.asarray(low, float)
    m = np.isfinite(h) & np.isfinite(l)
    h, l = h[m], l[m]
    diff = l - h
    if diff.size < 3:
        return {"n": int(diff.size), "p_one_tailed": np.nan, "dz": np.nan,
                "n_same_dir": 0, "median_high": np.nan, "median_low": np.nan,
                "delta_median": np.nan}
    try:
        _, p_one = sps.wilcoxon(l, h, alternative="greater")
    except ValueError:
        p_one = 1.0
    sd = diff.std(ddof=1)
    dz = float(diff.mean() / sd) if sd > 0 else np.nan
    return {"n": int(diff.size), "p_one_tailed": float(p_one), "dz": dz,
            "n_same_dir": int((diff > 0).sum()),
            "median_high": float(np.median(h)), "median_low": float(np.median(l)),
            "delta_median": float(np.median(diff))}


def decision(pass_rate: float, main_thr: float, down_thr: float) -> str:
    if pass_rate >= main_thr:
        return "MAIN_ANALYSIS(>=80%)"
    if pass_rate >= down_thr:
        return "DOWNGRADE(60-79%)"
    return "PAUSE_MAIN(<60%)"


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    df = load_eye_csv(Path(args.eye_csv))
    print(f"Eye-metrics CSV: {len(df)} rows | subjects {df['id'].nunique()} | "
          f"difficulties {sorted(df['difficulty'].unique())} | states {sorted(df['state'].unique())}")

    per_subject_rows, stats_rows, summary = [], [], {"config": vars(args)}
    included_by_cond = {}

    for cond in args.conditions:
        cdf = condition_frame(df, cond)
        if cdf.empty:
            print(f"\n[condition {cond}] no rows — skipped")
            continue
        subjects = sorted(cdf["id"].unique())
        # per-indicator paired stats + per-subject deltas
        deltas = {col: {} for col, _, _ in INDICATORS}
        for col, kind, direction in INDICATORS:
            vals = indicator_value(cdf, col, kind)
            if vals.empty:
                print(f"  [warn] indicator '{col}' unavailable for condition {cond}")
                continue
            high_map = {s: vals.get((s, HIGH), np.nan) for s in subjects}
            low_map = {s: vals.get((s, LOW), np.nan) for s in subjects}
            h = np.array([high_map[s] for s in subjects], float)
            l = np.array([low_map[s] for s in subjects], float)
            for s, hv, lv in zip(subjects, h, l):
                deltas[col][s] = (lv - hv) * direction if (np.isfinite(hv) and np.isfinite(lv)) else np.nan
            st = paired_wilcoxon(h, l)
            st.update({"condition": cond, "indicator": col, "direction_expected": direction})
            stats_rows.append(st)

        # per-subject PASS = at least one indicator同向 (>0 after direction alignment)
        passed = []
        for s in subjects:
            ds = {col: deltas[col].get(s, np.nan) for col, _, _ in INDICATORS if deltas[col]}
            same_dir = {col: (np.isfinite(v) and v > 0) for col, v in ds.items()}
            ok = any(same_dir.values())
            passed.append(ok)
            row = {"condition": cond, "id": s, "PASS": bool(ok),
                   "n_indicators_same_dir": int(sum(same_dir.values())),
                   "n_indicators_tested": int(len(ds))}
            for col, v in ds.items():
                row[f"delta_{col}"] = v
                row[f"same_dir_{col}"] = bool(same_dir.get(col, False))
            per_subject_rows.append(row)
        pass_rate = float(np.mean(passed)) if passed else float("nan")
        dec = decision(pass_rate, args.pass_threshold_main, args.pass_threshold_downgrade)
        included_by_cond[cond] = [s for s, p in zip(subjects, passed) if p]
        summary[f"condition_{cond}"] = {
            "n_subjects": len(subjects), "n_passed": int(sum(passed)),
            "pass_rate": pass_rate, "decision": dec,
            "failed_subjects": [s for s, p in zip(subjects, passed) if not p],
        }
        print(f"\n[condition {cond}] pass {int(sum(passed))}/{len(subjects)} = {pass_rate:.0%} -> {dec}")
        for r in stats_rows:
            if r["condition"] == cond:
                print(f"  {r['indicator']:>32s}: high {r['median_high']:.3g} -> low {r['median_low']:.3g} "
                      f"| same-dir {r['n_same_dir']}/{r['n']} | p(1-tail)={r['p_one_tailed']:.2e} | dz={r['dz']:.2f}")

    if per_subject_rows:
        pd.DataFrame(per_subject_rows).to_csv(out / "per_subject_pass.csv", index=False, float_format="%.6g")
    if stats_rows:
        pd.DataFrame(stats_rows).to_csv(out / "manipulation_stats.csv", index=False, float_format="%.6g")
    # main-analysis inclusion list = pass on the PRIMARY condition ('all' if present)
    primary = "all" if "all" in included_by_cond else (args.conditions[0] if included_by_cond else None)
    if primary:
        inc = included_by_cond[primary]
        pd.DataFrame({"id": inc, "condition": primary, "included_in_main": True}).to_csv(
            out / "included_subjects.csv", index=False)
        summary["primary_condition"] = primary
        summary["n_included_main"] = len(inc)
        summary["included_subjects"] = inc

    summary["note"] = ("通过率决策：≥80% 主分析；60–79% 降级；<60% 暂停主分析。"
                       "未通过者附录报告，全样本敏感性同时报告。"
                       "σ/IQR/θ/LF/MF/D_alert 不用于操纵检验；无 EEG，>=500ms 仅称 prolonged eye closure。")
    (out / "manipulation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
