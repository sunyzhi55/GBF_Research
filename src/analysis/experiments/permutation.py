"""T5 — Window-level permutation test in the CORRECT direction (plan 20260920).

The deprecated test checked ΔLF < 0 (LF decrease), but LF actually RISES in low
focus, so it returned p=1.0 by construction. The plan now requires testing the
quantities that actually increase: Δσ > 0, ΔIQR > 0, ΔTOTAL(0.1-2Hz) > 0,
ΔD_alert > 0.

For each subject and statistic: observed Δ = mean(low-focus windows) −
mean(high-focus windows); permute the condition labels across that subject's
windows (preserving per-condition counts = block sizes), recompute Δ, repeat
--n-perm times; one-tailed p = fraction of permuted Δ >= observed (the real
effect must sit in the UPPER tail). A group-level test averages per-subject Δ
and permutes within each subject simultaneously.

Input  : --features operator_features_n19.csv
Outputs: permutation_correct_direction.csv, permutation_summary.json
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

STATS = ["sigma", "iqr", "theta", "abs_TOTAL", "d_alert_abs", "d_alert_norm"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T5 window-level permutation test (correct direction, Δ>0)")
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--output-dir", type=str, default=P.out("discriminability"))
    p.add_argument("--out-prefix", type=str, default="",
                   help="filename prefix for the artefacts (e.g. n20_ or tf_before_)")
    p.add_argument("--stats", type=str, nargs="*", default=STATS)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def perm_one_subject(high: np.ndarray, low: np.ndarray, n_perm: int, seed: int) -> dict:
    """One-tailed permutation for Δ = mean(low) − mean(high) > 0."""
    high = high[np.isfinite(high)]; low = low[np.isfinite(low)]
    n_hi, n_lo = high.size, low.size
    if n_hi < 2 or n_lo < 2:
        return {"n_high": n_hi, "n_low": n_lo, "delta_obs": float("nan"),
                "p_one_tailed": float("nan"), "perm_95pct": float("nan")}
    pooled = np.concatenate([high, low])
    delta_obs = float(low.mean() - high.mean())
    rng = np.random.default_rng(seed)
    n = pooled.size
    count = 0
    perm = np.empty(n_perm)
    for i in range(n_perm):
        idx = rng.permutation(n)
        d = pooled[idx[n_hi:]].mean() - pooled[idx[:n_hi]].mean()
        perm[i] = d
        if d >= delta_obs:
            count += 1
    return {"n_high": int(n_hi), "n_low": int(n_lo), "delta_obs": delta_obs,
            "p_one_tailed": float((1 + count) / (1 + n_perm)),
            "perm_95pct": float(np.percentile(perm, 95)), "perm_mean": float(perm.mean())}


def perm_group(by_subj: dict, n_perm: int, seed: int) -> dict:
    """Group Δ = mean over subjects of per-subject Δ; permute within each subject."""
    subjects = [s for s in by_subj if by_subj[s][0].size >= 2 and by_subj[s][1].size >= 2]
    if not subjects:
        return {"n_subjects": 0, "group_delta_obs": float("nan"), "p_one_tailed": float("nan")}
    obs = float(np.mean([by_subj[s][1].mean() - by_subj[s][0].mean() for s in subjects]))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        means = []
        for s in subjects:
            hi, lo = by_subj[s]
            pooled = np.concatenate([hi, lo]); n_hi = hi.size
            idx = rng.permutation(pooled.size)
            means.append(pooled[idx[n_hi:]].mean() - pooled[idx[:n_hi]].mean())
        if float(np.mean(means)) >= obs:
            count += 1
    return {"n_subjects": len(subjects), "group_delta_obs": obs,
            "p_one_tailed": float((1 + count) / (1 + n_perm))}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    fpath = Path(args.features)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run 'python scripts/gbf.py build' first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    stats = [s for s in args.stats if s in feat.columns]
    print(f"Operator features: {len(feat)} windows | {feat.subject_id.nunique()} subjects | stats={stats}")

    rows, summary = [], {"config": vars(args), "per_stat": {}}
    for stat in stats:
        by_subj = {}
        for s, g in feat.groupby("subject_id"):
            hi = g.loc[g.state == fo.ALERT, stat].to_numpy(float)
            lo = g.loc[g.state == fo.FATIGUE, stat].to_numpy(float)
            if np.isfinite(hi).sum() >= 2 and np.isfinite(lo).sum() >= 2:
                by_subj[s] = (hi, lo)
                r = perm_one_subject(hi, lo, args.n_perm, args.seed + (hash(s + stat) % 10000))
                r.update({"stat": stat, "subject_id": s})
                rows.append(r)
        g = perm_group(by_subj, args.n_perm, args.seed)
        g.update({"stat": stat, "subject_id": "GROUP"})
        rows.append(g)
        subj_rows = [r for r in rows if r["stat"] == stat and r["subject_id"] != "GROUP"]
        n_sig = sum(1 for r in subj_rows if np.isfinite(r.get("p_one_tailed", np.nan)) and r["p_one_tailed"] < args.alpha)
        n_pos = sum(1 for r in subj_rows if np.isfinite(r.get("delta_obs", np.nan)) and r["delta_obs"] > 0)
        summary["per_stat"][stat] = {
            "group_delta_obs": g["group_delta_obs"], "group_p": g["p_one_tailed"],
            "n_subjects": len(subj_rows), "n_delta_positive": n_pos, "n_significant": n_sig,
        }
        print(f"  [{stat:>12s}] group Δ={g['group_delta_obs']:+.4g} p={g['p_one_tailed']:.4f} | "
              f"Δ>0 {n_pos}/{len(subj_rows)} | p<{args.alpha} {n_sig}/{len(subj_rows)}")

    pd.DataFrame(rows).to_csv(out / f"{args.out_prefix}permutation_direction.csv", index=False, float_format="%.6g")
    summary["note"] = ("置换检验已按实际方向重做（Δ=低−高，期望>0，单尾上侧）。"
                       "窗口级标签置换保持各条件窗口数（块大小）；段内自相关未完全消除，"
                       "时间控制组缺失由置换统计补偿。σ/IQR/TOTAL/D_alert_abs 应显著；"
                       "若某统计量不显著→该指标的条件效应不能排除时间顺序。")
    (out / f"{args.out_prefix}permutation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
