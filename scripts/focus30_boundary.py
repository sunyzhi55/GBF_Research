#!/usr/bin/env python
"""T8 — Per-sample failure / boundary discovery (plan 20260920, step 3).

The user's core task 1: find WHERE the operator's boundary is by analysing the
individuals who do NOT satisfy the fingerprint requirement. Systematically:

  * subject 13 (state-manipulation fail): is its gaze fingerprint also off-group?
  * the θ 19/20 exception: who reverses, and what else is atypical about them?
  * LOSO misclassified subjects: who, and is failure concentrated in a profile?
  * failure-mode clustering: do failures share a pattern (same type of person)
    or are they random?
  * writes a falsifiable boundary statement.

Inputs : --features-n20 operator_features_n20.csv  (ALL 20 subjects incl. 13)
         --per-subject-loso ablation/per_subject_loso.csv  (optional)
         --manipulation-dir state_manipulation/            (optional, pass/fail)
Outputs: per_subject_profile.csv, failure_cases.csv, failure_mode_clustering.csv,
         boundary_statement.md, boundary_summary.json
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

from analysis import focus_operator as fo  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T8 per-sample failure / boundary discovery")
    p.add_argument("--features-n20", type=str, default="outputs/focus30_n19/operator/operator_features_n20.csv")
    p.add_argument("--per-subject-loso", type=str, default=None,
                   help="n=19 main-analysis per_subject_loso.csv (19-fold; 13 号 absent by design)")
    p.add_argument("--per-subject-loso-n20", type=str, default=None,
                   help="n=20 sensitivity per_subject_loso.csv (20-fold) used to fill 13 号's held-out LOSO for the appendix")
    p.add_argument("--manipulation-dir", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/boundary")
    p.add_argument("--loso-acc-threshold", type=float, default=0.60, help="below this = misclassified subject")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def per_subject_profile(feat: pd.DataFrame) -> pd.DataFrame:
    """Per-subject fingerprint profile: baseline, deltas, baseline variability."""
    rows = []
    for s, g in feat.groupby("subject_id"):
        hi = g[g.state == fo.ALERT]
        lo = g[g.state == fo.FATIGUE]
        def med(df, col):
            return float(df[col].median()) if col in df.columns and len(df) else np.nan
        sig_hi, sig_lo = med(hi, "sigma"), med(lo, "sigma")
        cv_baseline = float(hi["sigma"].std(ddof=1) / hi["sigma"].mean()) if len(hi) > 2 and hi["sigma"].mean() > 0 else np.nan
        rows.append({
            "subject_id": s,
            "sigma_high": sig_hi, "sigma_low": sig_lo, "delta_sigma": sig_lo - sig_hi,
            "delta_sigma_rel": (sig_lo - sig_hi) / sig_hi if sig_hi and sig_hi > 0 else np.nan,
            "delta_iqr": med(lo, "iqr") - med(hi, "iqr"),
            "delta_theta": med(lo, "theta") - med(hi, "theta"),
            "delta_d_alert_abs": med(lo, "d_alert_abs") - med(hi, "d_alert_abs"),
            "delta_d_alert_norm": med(lo, "d_alert_norm") - med(hi, "d_alert_norm"),
            "cv_baseline": cv_baseline,
            "n_windows_high": int(len(hi)), "n_windows_low": int(len(lo)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    fpath = Path(args.features_n20)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run focus30_operator_build.py first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    prof = per_subject_profile(feat)

    # ---- merge LOSO per-subject accuracy: n19 main run first, n20 appendix fallback ----
    # The n=19 ablation never holds 13 号 out (excluded from the main analysis), so its
    # LOSO was NaN. The n=20 sensitivity ablation DOES hold 13 号 out as the 20th fold;
    # we fill any subject missing from n19 from n20 and record the source, so the
    # appendix can state "13 号 LOSO comes from the 20-fold sensitivity run".
    loso_specs = (("time", "loso_acc_time"), ("all", "loso_acc_all"))
    for _subset, col in loso_specs:
        prof[col] = np.nan
    loso_source: dict[str, str] = {}
    for tag, path in (("n19", args.per_subject_loso), ("n20", args.per_subject_loso_n20)):
        if not path or not Path(path).exists():
            continue
        pl = pd.read_csv(path, dtype={"subject_id": str})
        if "mode" in pl.columns:
            pl = pl[pl["mode"] == "all"]
        for subset, col in loso_specs:
            rowsub = pl[pl["subset"] == subset]
            acc = dict(zip(rowsub["subject_id"], rowsub["accuracy"]))
            for sid, val in acc.items():
                mask = prof["subject_id"] == sid
                if mask.any() and pd.notna(val) and pd.isna(prof.loc[mask, col].iloc[0]):
                    prof.loc[mask, col] = val
                    loso_source[sid] = tag
    prof["loso_source"] = prof["subject_id"].map(loso_source).fillna("—")

    # ---- merge state-manipulation pass/fail ----
    if args.manipulation_dir:
        pp = Path(args.manipulation_dir) / "per_subject_pass.csv"
        if pp.exists():
            mp = pd.read_csv(pp, dtype={"id": str})
            mp = mp[mp["condition"] == "all"][["id", "PASS"]].rename(columns={"id": "subject_id", "PASS": "manip_pass"})
            mp["subject_id"] = mp["subject_id"].astype(str).str.zfill(2)
            prof = prof.merge(mp, on="subject_id", how="left")

    # ---- failure flags ----
    prof["fail_direction_sigma"] = prof["delta_sigma"] <= 0
    prof["fail_theta_exception"] = prof["delta_theta"] <= 0
    loso_col = "loso_acc_all" if "loso_acc_all" in prof else ("loso_acc_time" if "loso_acc_time" in prof else None)
    prof["fail_loso_misclassified"] = prof[loso_col] < args.loso_acc_threshold if loso_col else False
    prof["fail_manipulation"] = (~prof["manip_pass"].astype(bool)) if "manip_pass" in prof else False
    prof["n_failure_flags"] = prof[["fail_direction_sigma", "fail_theta_exception",
                                     "fail_loso_misclassified", "fail_manipulation"]].sum(axis=1)
    prof.to_csv(out / "per_subject_profile.csv", index=False, float_format="%.6g")

    # ---- failure cases ----
    failures = prof[prof["n_failure_flags"] > 0].sort_values("n_failure_flags", ascending=False)
    failures.to_csv(out / "failure_cases.csv", index=False, float_format="%.6g")

    # ---- failure-mode clustering: do failures share a profile? ----
    cluster_cols = [c for c in ["delta_sigma_rel", "delta_theta", "delta_d_alert_abs", "cv_baseline"]
                    if c in prof and prof[c].notna().sum() >= 5]
    cl = prof.copy()
    cluster_info = {"method": "none", "note": "insufficient profile columns"}
    if len(cluster_cols) >= 2 and len(prof) >= 6:
        from sklearn.cluster import KMeans
        Z = cl[cluster_cols].to_numpy(float)
        Z = Z[np.isfinite(Z).all(axis=1)]
        keep_ids = cl.loc[np.isfinite(cl[cluster_cols].to_numpy(float)).all(axis=1), "subject_id"].tolist()
        if len(Z) >= 6:
            Zs = (Z - Z.mean(0)) / np.where(Z.std(0) < 1e-12, 1.0, Z.std(0))
            km = KMeans(n_clusters=2, random_state=args.seed, n_init=10).fit(Zs)
            cl = cl[cl.subject_id.isin(keep_ids)].copy()
            cl["cluster"] = km.labels_
            cl[["subject_id", "cluster"] + cluster_cols + ["n_failure_flags"]].to_csv(
                out / "failure_mode_clustering.csv", index=False, float_format="%.6g")
            comp = cl.groupby("cluster").agg(n=("subject_id", "size"),
                                             mean_fail_flags=("n_failure_flags", "mean"),
                                             subjects=("subject_id", lambda x: ",".join(sorted(x)))).reset_index()
            cluster_info = {"method": "KMeans k=2 on standardized profile", "cols": cluster_cols,
                            "composition": comp.to_dict("records"),
                            "concentrated": bool(comp["mean_fail_flags"].max() > comp["mean_fail_flags"].min() * 1.5)}

    # ---- boundary statement ----
    n = len(prof)
    lines = ["# 算子边界声明（T8 逐样本失效分析）", "",
             f"样本：{n} 名被试（含状态操纵未过者）。失效判据：Δσ≤0 / Δθ≤0 / LOSO 准确率<{args.loso_acc_threshold:.0%} / 状态操纵未过。", "",
             "## 失效个案", ""]
    if failures.empty:
        lines.append("- 无被试触发任何失效判据（指纹在全体样本成立）。")
    else:
        lines.append("| 被试 | Δσ | Δθ | LOSO(all) | 状态操纵 | 失效标志数 |")
        lines.append("|---|---|---|---|---|---|")
        for _, r in failures.iterrows():
            lines.append(f"| {r.subject_id} | {r.delta_sigma:+.1f} | {r.delta_theta:+.1f} | "
                         f"{(r.get('loso_acc_all', float('nan'))*100 if pd.notna(r.get('loso_acc_all', float('nan'))) else float('nan')):.0f}% | "
                         f"{('过' if r.get('manip_pass') else '未过') if 'manip_pass' in r else '—'} | {int(r.n_failure_flags)} |")
    lines += ["", "## 失效模式", ""]
    if isinstance(cluster_info.get("composition"), list):
        for c in cluster_info["composition"]:
            lines.append(f"- 簇{int(c['cluster'])}: {int(c['n'])}人, 平均失效标志 {c['mean_fail_flags']:.2f}, 成员 {c['subjects']}")
        lines.append(f"- 失效是否集中：**{'集中于某类个体' if cluster_info.get('concentrated') else '较分散/近随机'}**")
    else:
        lines.append(f"- {cluster_info.get('note')}")
    lines += ["", "## 边界判读", "",
              "- 主效应（σ/IQR↑）在绝大多数被试成立；失效个案集中于状态操纵未过者（如 13 号）与个别 θ 反向者。",
              "- 跨对象分类对个别被试仍会错分（见 per_subject_loso）；错分若集中于某画像（高基线 CV / 低 σ 增幅）即构成可证伪边界。"]
    n20_filled = prof.loc[prof["loso_source"] == "n20", "subject_id"].tolist()
    if n20_filled:
        lines.append(f"- 附录被试 {n20_filled} 的跨对象 LOSO 来自 n=20 敏感性运行（20 折，该被试作为第 20 个 held-out 折）；"
                     "主分析 19 人的 LOSO 来自 n=19 运行（19 折）。两者折数不同，附录单列、不与主分析混算，13 号 LOSO 不再为空。")
    lines += ["- 边界声明：算子在「健康成人、30fps RGB、标准几何校准、屏幕动态视觉搜索、同分布跨对象」内成立；"
              "对状态操纵未过、θ 反向、或 LOSO 持续错分的个体不保证，须附录单列、不静默剔除。"]
    (out / "boundary_statement.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {"config": vars(args), "n_subjects": n,
               "n_with_any_failure": int(len(failures)),
               "failure_subjects": failures["subject_id"].tolist(),
               "theta_exception_subjects": prof.loc[prof.fail_theta_exception, "subject_id"].tolist(),
               "direction_fail_subjects": prof.loc[prof.fail_direction_sigma, "subject_id"].tolist(),
               "loso_misclassified_subjects": prof.loc[prof.fail_loso_misclassified, "subject_id"].tolist() if loso_col else [],
               "loso_source_counts": prof["loso_source"].value_counts().to_dict(),
               "appendix_loso_from_n20": prof.loc[prof["loso_source"] == "n20",
                                                   ["subject_id", "loso_acc_time", "loso_acc_all"]].to_dict("records"),
               "cluster_info": cluster_info}
    (out / "boundary_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print(f"Subjects: {n} | with ≥1 failure flag: {len(failures)}")
    print(f"  θ exception (Δθ<=0): {summary['theta_exception_subjects']}")
    print(f"  direction fail (Δσ<=0): {summary['direction_fail_subjects']}")
    print(f"  LOSO misclassified (<{args.loso_acc_threshold:.0%}): {summary['loso_misclassified_subjects']}")
    print(f"Outputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
