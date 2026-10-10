#!/usr/bin/env python
"""§12.12 Self-anchoring control + dual-pathway mechanism check (S4.12).

The plan's "参照系之争" (task-anchored vs self-anchored). L2 保底 is independent
of the branch outcome; the branch only decides whether the Discussion may add
the L3 extension. Geometry calibration does NOT enter this control.

Steps
-----
1. Self-anchored Δσ: per subject, baseline = mean σ over HIGH-focus windows;
   σ_self(window) = σ(window) − baseline. Group-level paired Wilcoxon on the
   per-subject low−high change + direction consistency ("对校准后数据重新做组
   水平检验和一致性比例").
2. CV_baseline ~ ΔLF + HighFocus_LF  (OLS, subject level).
     residual   -> CV_stability
     fitted     -> CV_low_focus_suscept
   Pearson(CV_stability, CV_low_focus_suscept).
3. Dual-pathway random-intercept mixed models (window level):
     Model 1: σ_self ~ CV_stability        × Condition + (1|Subject)
     Model 2: σ_self ~ CV_low_focus_suscept × Condition + (1|Subject)
4. Branch decision:
     A (noise masking): post-calibration Condition effect NS **and**
                        CV_stability moderation significant.
     B (signal erasure): Condition effect still significant **and**
                        CV_stability moderation NOT significant.
     otherwise AMBIGUOUS / exploratory.

Inputs : --results-dir/gamma_params_table.csv   (window σ = std_dev)
         --freq-dir/band_abs_power.csv          (per-segment LF absolute power;
                                                 from focus30_frequency.py)
Outputs: <output-dir>/{self_anchor.csv, dual_pathway_models.csv,
         branch_decision.json}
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

from analysis.focus_stats import mixedlm_interaction, ols, subject_level_moderation  # noqa: E402

ALERT, FATIGUE = "alert", "fatigue"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§12.12 self-anchoring control + dual-pathway mechanism (S4.12)")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--freq-dir", type=str, default="outputs/focus30/frequency")
    p.add_argument("--output-dir", type=str, default="outputs/focus30/self_anchor")
    p.add_argument("--task-mode", type=str, default="all", choices=["all", "easy", "hard"])
    p.add_argument("--nperseg", type=int, default=1024, help="which Welch band_abs_power row to use for LF")
    p.add_argument("--sigma-col", type=str, default="std_dev")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_gamma(results_dir: Path, sigma_col: str) -> pd.DataFrame:
    path = results_dir / "gamma_params_table.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}; run extract_gamma_params.py first")
    df = pd.read_csv(path, dtype={"subject_id": str})
    if sigma_col not in df.columns:
        raise SystemExit(f"gamma table lacks '{sigma_col}'")
    return df


def load_lf(freq_dir: Path, nperseg: int) -> pd.DataFrame | None:
    path = freq_dir / "band_abs_power.csv"
    if not path.exists():
        print(f"[warn] {path} not found — ΔLF/HighFocus_LF unavailable; "
              f"running self-anchored Δσ only (branch decision skipped)")
        return None
    df = pd.read_csv(path, dtype={"subject_id": str})
    if nperseg in set(df["nperseg"]):
        df = df[df["nperseg"] == nperseg]
    else:
        print(f"[warn] nperseg={nperseg} not in band_abs_power; using all rows")
    return df


def per_subject_lf(lf_df: pd.DataFrame) -> dict:
    """{(subj): (high_lf, low_lf)} averaged across tasks (the 'all' LF)."""
    g = lf_df.groupby(["subject_id", "state"])["abs_LF"].mean()
    out = {}
    for subj in lf_df["subject_id"].unique():
        hi = g.get((subj, ALERT), np.nan)
        lo = g.get((subj, FATIGUE), np.nan)
        out[subj] = (float(hi), float(lo))
    return out


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    gamma = load_gamma(Path(args.results_dir), args.sigma_col)
    mode = args.task_mode
    sub = gamma if mode in ("all", "both") else gamma[gamma["task_type"] == mode]
    sub = sub.dropna(subset=[args.sigma_col])
    lf_df = load_lf(Path(args.freq_dir), args.nperseg)
    lf_map = per_subject_lf(lf_df) if lf_df is not None else {}

    subjects = sorted(sub["subject_id"].unique())
    rows = []
    long_rows = []          # window-level long format for the mixed models
    for s in subjects:
        g = sub[sub["subject_id"] == s]
        hi = g[g["state"] == ALERT][args.sigma_col].to_numpy(float)
        lo = g[g["state"] == FATIGUE][args.sigma_col].to_numpy(float)
        if hi.size < 2 or lo.size < 2:
            continue
        sigma_high = float(hi.mean())
        sigma_low = float(lo.mean())
        d_sigma = sigma_low - sigma_high
        rel = d_sigma / sigma_high if sigma_high > 0 else np.nan
        # CV_baseline = within-high-focus variability of σ (trait stability index)
        cv_baseline = float(hi.std(ddof=1) / hi.mean()) if hi.mean() > 0 else np.nan
        high_lf, low_lf = lf_map.get(s, (np.nan, np.nan))
        d_lf = (low_lf - high_lf) if (np.isfinite(high_lf) and np.isfinite(low_lf)) else np.nan
        rows.append({"subject_id": s, "task_mode": mode, "sigma_high": sigma_high,
                     "sigma_low": sigma_low, "delta_sigma_self": d_sigma,
                     "delta_sigma_relative": rel, "cv_baseline": cv_baseline,
                     "high_focus_lf": high_lf, "low_focus_lf": low_lf, "delta_lf": d_lf})
        # window-level self-anchored σ (baseline subtracted) + Condition
        for _, w in g.iterrows():
            long_rows.append({"subject_id": s, "condition": 1.0 if w["state"] == FATIGUE else 0.0,
                              "sigma_self": float(w[args.sigma_col]) - sigma_high})

    sa = pd.DataFrame(rows)
    if sa.empty:
        raise SystemExit("no subject with both high- and low-focus windows")
    sa.to_csv(out / "self_anchor.csv", index=False, float_format="%.6g")

    # ---- group-level test on the self-anchored change ----
    d = sa["delta_sigma_self"].to_numpy(float)
    d = d[np.isfinite(d)]
    try:
        _, p_group = sps.wilcoxon(sa["sigma_low"], sa["sigma_high"], alternative="greater")
    except ValueError:
        p_group = 1.0
    consistency = float((d > 0).mean()) if d.size else float("nan")
    dz = float(d.mean() / d.std(ddof=1)) if d.size > 1 and d.std(ddof=1) > 0 else float("nan")
    print(f"[self-anchored Δσ, mode={mode}] low>high in {int((d>0).sum())}/{len(d)} subjects "
          f"(consistency {consistency:.0%}) | p={p_group:.2e} | dz={dz:.2f}")

    summary = {"config": vars(args), "n_subjects": int(len(sa)),
               "group_p_low_gt_high": float(p_group), "consistency": consistency,
               "cohen_dz": dz, "delta_sigma_median": float(np.median(d)) if d.size else float("nan")}

    # ---- CV_baseline ~ ΔLF + HighFocus_LF ----
    reg = sa.dropna(subset=["cv_baseline", "delta_lf", "high_focus_lf"])
    branch = {"decidable": False, "reason": "ΔLF unavailable (run focus30_frequency.py first)"}
    models_rows = []
    if len(reg) >= 5:
        fit = ols(reg["cv_baseline"].to_numpy(float),
                  reg[["delta_lf", "high_focus_lf"]].to_numpy(float))
        reg = reg.assign(cv_stability=fit["resid"], cv_low_focus_suscept=fit["fitted"])
        pr, pp = sps.pearsonr(reg["cv_stability"], reg["cv_low_focus_suscept"])
        summary["cv_regression"] = {
            "n": int(len(reg)), "beta_delta_lf": float(fit["beta"][1]),
            "beta_high_focus_lf": float(fit["beta"][2]),
            "p_delta_lf": float(fit["p"][1]), "p_high_focus_lf": float(fit["p"][2]),
            "pearson_stability_vs_suscept": float(pr), "pearson_p": float(pp),
            "pearson_caveat": ("CV_stability is the OLS residual and CV_low_focus_suscept the "
                               "OLS fitted value of the SAME regression, so they are orthogonal "
                               "by construction (r ~= 0 always). Reported for spec-completeness "
                               "(§12.12) only; it is NOT an empirical finding. The two moderators "
                               "are used as independent pathways in the dual mixed models below."),
        }
        print(f"[CV_baseline ~ ΔLF + HighFocus_LF] n={len(reg)} | "
              f"β_ΔLF={fit['beta'][1]:.3g} (p={fit['p'][1]:.3g}) | "
              f"Pearson(CV_stability, CV_low_focus_suscept)={pr:.3f} (p={pp:.3g})")

        # ---- dual-pathway mixed models on WINDOW-level σ_self (comparison only;
        #      a subject-level moderator interacted with thousands of
        #      autocorrelated windows is pseudo-replicated and inflates p) ----
        long_df = pd.DataFrame(long_rows)
        long_df = long_df.merge(reg[["subject_id", "cv_stability", "cv_low_focus_suscept"]],
                                on="subject_id", how="inner")
        for name, moderator in (("model1_cv_stability", "cv_stability"),
                                ("model2_cv_low_focus_suscept", "cv_low_focus_suscept")):
            res = mixedlm_interaction(long_df, "sigma_self", moderator, "condition", "subject_id")
            res["model"] = name
            models_rows.append(res)
            print(f"[window-level {name}] condition β={res['beta_condition']:.3g} (p={res['p_condition']:.3g}) | "
                  f"interaction β={res['beta_interaction']:.3g} (p={res['p_interaction']:.3g}) | {res['method']} "
                  f"| pseudo-replicated n_obs={res['n_obs']} windows")

        # ---- SUBJECT-LEVEL moderation (correct unit for individual differences) ----
        # per-subject Δσ regressed on the per-subject moderator (n≈20); this is
        # algebraically the between-subject interaction and is NOT inflated by
        # window-level pseudo-replication.
        subj_mod = reg[["subject_id", "cv_stability", "cv_low_focus_suscept"]].merge(
            sa[["subject_id", "delta_sigma_self"]], on="subject_id", how="inner")
        sl_rows = []
        for moderator in ("cv_stability", "cv_low_focus_suscept"):
            slm = subject_level_moderation(subj_mod["delta_sigma_self"].to_numpy(float),
                                           subj_mod[moderator].to_numpy(float))
            slm["moderator"] = moderator
            sl_rows.append(slm)
            print(f"[subject-level moderation] Δσ ~ {moderator}: β={slm['beta']:.3g} "
                  f"p={slm['p']:.3g} | pearson r={slm['pearson_r']:+.3f} (n={slm['n']})")
        if sl_rows:
            pd.DataFrame(sl_rows).to_csv(out / "subject_level_moderation.csv", index=False, float_format="%.6g")
        sl_map = {r["moderator"]: r for r in sl_rows}

        # ---- branch decision on the SUBJECT-LEVEL unit ----
        cond_sig = bool(np.isfinite(p_group) and p_group < args.alpha and float(np.median(d)) > 0)
        m1_sl = sl_map.get("cv_stability", {})
        mod_sig = bool(np.isfinite(m1_sl.get("p", np.nan)) and m1_sl["p"] < args.alpha)
        if (not cond_sig) and mod_sig:
            branch = {"decidable": True, "branch": "A", "label": "noise masking (噪声掩盖)",
                      "implication": "讨论可增加 L3 扩展（从校准个体升级为锚定任务）"}
        elif cond_sig and (not mod_sig):
            branch = {"decidable": True, "branch": "B", "label": "signal erasure (信号抹除)",
                      "implication": "保持 L2，不升级 L3，做个体亚型探索"}
        else:
            branch = {"decidable": False, "branch": "ambiguous",
                      "reason": f"condition_sig={cond_sig}, moderator_sig={mod_sig}",
                      "implication": "L2 保底不变；分支 A/B 仅选一个写入讨论，当前不可判定"}
        m1_win = next((r for r in models_rows if r["model"] == "model1_cv_stability"), {})
        branch.update({
            "decision_unit": "subject-level (n≈20); window-level retained for comparison only",
            "condition_p_subject": float(p_group),
            "condition_sig": cond_sig,
            "moderation_p_subject": m1_sl.get("p", float("nan")),
            "moderation_beta_subject": m1_sl.get("beta", float("nan")),
            "moderation_pearson_r_subject": m1_sl.get("pearson_r", float("nan")),
            "moderator_sig": mod_sig,
            "condition_p_window": m1_win.get("p_condition", float("nan")),
            "interaction_p_window": m1_win.get("p_interaction", float("nan")),
            "interaction_beta_window": m1_win.get("beta_interaction", float("nan")),
        })
    else:
        print("[warn] fewer than 5 subjects with ΔLF — CV regression and branch decision skipped")

    if models_rows:
        pd.DataFrame(models_rows).to_csv(out / "dual_pathway_models.csv", index=False, float_format="%.6g")
    summary["branch_decision"] = branch
    summary["note"] = ("L2 保底独立于分支 A/B；几何校准不参与该对照。"
                       "CV_baseline=高专注期 σ 的变异系数（个体稳定性的特质指标）；"
                       "CV_stability=CV_baseline 对 ΔLF+HighFocus_LF 回归的残差；"
                       "CV_low_focus_suscept=拟合值。混合模型为随机截距 (1|Subject)，"
                       "statsmodels 缺失时自动回退被试内固定效应估计。"
                       "分支判定以【被试级调节】(per-subject Δσ ~ moderator, n≈20) 为准——这是个体差异"
                       "调节的正确单元；窗口级交互仅作对照，因为被试级调节变量与数千个自相关窗口交互会"
                       "伪重复(pseudo-replication)、低估 SE、夸大显著性。")
    (out / "branch_decision.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nbranch decision: {branch.get('branch', branch.get('reason'))}")
    print(f"Outputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
