#!/usr/bin/env python
"""Experiments 2 / 3 / 5 — Δ-framework verification (plan v3, supervisor 20260831).

  Experiment 2 (H1 + H2, core evidence)
      Per participant: Alert baseline θ = median over Alert windows;
      Δθ per Fatigue window = θ̂_w − baseline; per-participant Δθ median.
      Group paired Wilcoxon on subject-level medians (θ↑, p<0.001, d_z>1.5)
      + one-sample Wilcoxon on the Δ medians + direction consistency
      (criterion ≥18/20).  σ / IQR / k are computed and reported
      descriptively; k is intentionally NOT gated (its direction is
      individual-dependent — the "stability loss" narrative).

  Experiment 3 (facial negative control)
      Identical Δ pipeline on the facial PCA scores (ΔPC1/ΔPC2);
      expected direction consistency < 60% and ellipse overlap > 90%.
      Staged execution supported via --fc-subjects (plan v3 建议3).

  Experiment 5 (LOSO transferability)
      Window-level linear SVM, leave-one-subject-out, three conditions:
      Δ features [Δθ, Δσ, ΔIQR, Δk]  vs  absolute features [θ, σ, IQR, k]
      vs  facial Δ features [ΔPC1, ΔPC2].

  Supplementary (descriptive, not gates)
      Compactness / separation of the subject-mean (k̂, θ̂) clouds:
      CV, radii, SR, permutation p, 95% ellipse overlap (Figure 3).

Inputs (from scripts/extract_gamma_params.py or extract_gamma_params_txt.py):
  <results-dir>/gamma_params_table.csv          per-window parameters (+iqr)
  <results-dir>/facial_pca_window_features.csv   optional facial PCA (pc1, pc2)
  <results-dir>/frame_deviations.npz             optional raw frames (fig1)
Outputs:
  stats/delta_tests.csv, delta_subject_summary.csv, supplementary_compactness.csv,
  loso_svm_results.csv, core_experiment_report.md, all_results.json
  figures/fig1..., fig2_forest..., fig3_confidence_ellipses..., fig5_loso...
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

from analysis import figures  # noqa: E402
from analysis.delta_framework import (  # noqa: E402
    METRIC_COLUMNS,
    delta_channel_analysis,
    delta_windows,
)
from analysis.gamma_window import fit_gamma_mle  # noqa: E402
from analysis.nature_style import set_nature_rc  # noqa: E402
from analysis.stats_tests import evaluate_channel  # noqa: E402

ADF_METRICS = ("theta", "sigma", "iqr", "k")
FACIAL_METRICS = ("pc1", "pc2")


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plan v3: Δθ framework H1/H2, facial control, LOSO classifier")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction",
                   help="Directory produced by extract_gamma_params(.txt).py")
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment")
    p.add_argument("--task-modes", type=str, nargs="*", default=None,
                   help="Task modes to analyse (default: auto-detect easy/hard + 'all')")
    p.add_argument("--gaipat-table", type=str, default=None,
                   help="Optional GAIPAT window table for the boundary-condition analysis")
    p.add_argument("--n-boot", type=int, default=5000, help="Bootstrap resamples for group d_z CI")
    p.add_argument("--n-boot-subject", type=int, default=2000, help="Bootstrap resamples per subject (forest CIs)")
    p.add_argument("--n-perm", type=int, default=1000, help="Permutations for the supplementary SR test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ellipse-level", type=float, default=0.95)
    p.add_argument("--p-threshold", type=float, default=0.001)
    p.add_argument("--dz-threshold", type=float, default=1.5)
    p.add_argument("--min-consistent", type=int, default=18,
                   help="H2 gate: participants with Δθ>0 must be at least this many (of n)")
    p.add_argument("--facial-consistency-max", type=float, default=0.6,
                   help="Negative-control gate: facial direction consistency must stay below this")
    p.add_argument("--fc-subjects", type=int, default=0,
                   help="Staged facial control: analyse only the first N subjects (0 = all; plan v3 建议3)")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--skip-negative-control", action="store_true")
    p.add_argument("--skip-supplementary", action="store_true",
                   help="Skip the descriptive compactness/ellipse block (saves permutation time)")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Gates
# ──────────────────────────────────────────────────────────────────────


def gates_h1_theta(res, p_thr: float, dz_thr: float) -> str:
    p_ok = np.isfinite(res.p_wilcoxon_two_sided) and res.p_wilcoxon_two_sided < p_thr
    dz_ok = np.isfinite(res.dz_aligned) and res.dz_aligned > dz_thr
    direction_ok = res.consistency > 0.5
    return "PASS" if (p_ok and dz_ok and direction_ok) else "FAIL"


def gate_h2_consistency(res, min_consistent: int) -> str:
    return "PASS" if res.n_consistent >= min_consistent else "FAIL"


def gate_facial_control(res, consistency_max: float) -> str:
    cons_ok = np.isfinite(res.consistency) and res.consistency < consistency_max
    p_ok = not np.isfinite(res.p_wilcoxon_two_sided) or res.p_wilcoxon_two_sided > 0.05
    if cons_ok and p_ok:
        return "PASS(expected-random)"
    return "FAIL"


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p <= 0.0:
        return "<1e-4"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


METRIC_DISPLAY = {"theta": "θ", "sigma": "σ", "iqr": "IQR", "k": "k", "pc1": "PC1", "pc2": "PC2"}


# ──────────────────────────────────────────────────────────────────────
# Experiment 5 — LOSO window-level linear SVM, three feature conditions
# ──────────────────────────────────────────────────────────────────────


def loso_window_svm(
    features: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    seed: int = 42,
) -> dict:
    """Leave-one-subject-out linear SVM on window-level features.

    Features are z-scored with training-fold statistics (no leakage).
    Returns aggregate accuracy, confusion matrix and per-fold detail.
    """
    from sklearn.svm import SVC

    subjects_unique = sorted(set(subjects.tolist()))
    y_true_all, y_pred_all, fold_acc = [], [], []
    for subj in subjects_unique:
        test_mask = subjects == subj
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue
        X_tr, X_te = features[train_mask], features[test_mask]
        mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd
        clf = SVC(kernel="linear", C=1.0, random_state=seed)
        clf.fit(X_tr, labels[train_mask])
        pred = clf.predict(X_te)
        y_true_all.extend(labels[test_mask].tolist())
        y_pred_all.extend(pred.tolist())
        fold_acc.append(float((labels[test_mask] == pred).mean()))

    y_true = np.asarray(y_true_all)
    y_pred = np.asarray(y_pred_all)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    n = int(y_true.size)
    return {
        "n_windows": n,
        "n_folds": len(fold_acc),
        "accuracy": float((y_true == y_pred).mean()) if n else float("nan"),
        "fold_accuracy_mean": float(np.mean(fold_acc)) if fold_acc else float("nan"),
        "fold_accuracy_std": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else float("nan"),
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
        "cm_tp": tp,
    }


def build_loso_conditions(df, facial_df, task_mode: str, mode_column: str = "task_type"):
    """Assemble the three LOSO feature conditions for one task mode.

    Returns dict condition_name -> (features, labels, subjects).
    """
    conditions: dict[str, tuple] = {}

    adf_pack = delta_windows(df, task_mode, ADF_METRICS, mode_column)
    if adf_pack is not None:
        X_delta, y, subjects, _ = adf_pack
        conditions["Delta features"] = (X_delta, y, subjects)
        # absolute features: same windows without baseline subtraction
        abs_cols = [METRIC_COLUMNS[m] for m in ADF_METRICS]
        sub_all = df.dropna(subset=abs_cols)
        if task_mode not in ("all", "both", "all_tasks"):
            sub_all = sub_all[sub_all[mode_column] == task_mode]
        X_abs = sub_all[abs_cols].to_numpy(dtype=np.float64)
        y_abs = (sub_all["state"] == "fatigue").to_numpy(dtype=np.int64)
        s_abs = sub_all["subject_id"].to_numpy()
        keep = np.isin(s_abs, np.unique(subjects))  # align subjects with the Δ condition
        conditions["Absolute features"] = (X_abs[keep], y_abs[keep], s_abs[keep])

    if facial_df is not None:
        face_pack = delta_windows(facial_df, task_mode, FACIAL_METRICS, mode_column)
        if face_pack is not None:
            X_fdelta, y_f, s_f, _ = face_pack
            conditions["Facial Δ features"] = (X_fdelta, y_f, s_f)

    return conditions


# ──────────────────────────────────────────────────────────────────────
# Figures
# ──────────────────────────────────────────────────────────────────────


def _aligned_arrays(points: dict):
    subjects = sorted({s for s, st in points if st == "alert"} & {s for s, st in points if st == "fatigue"})
    va = np.stack([points[(s, "alert")] for s in subjects]) if subjects else np.zeros((0, 2))
    vf = np.stack([points[(s, "fatigue")] for s in subjects]) if subjects else np.zeros((0, 2))
    return subjects, va, vf


def subject_mean_points(df, task_mode: str, k_col: str, theta_col: str, mode_column: str = "task_type"):
    sub = df
    if mode_column == "task_type" and task_mode not in ("all", "both", "all_tasks"):
        sub = sub[sub[mode_column] == task_mode]
    elif mode_column != "task_type":
        sub = sub[sub[mode_column] == task_mode]
    sub = sub[np.isfinite(sub[k_col]) & np.isfinite(sub[theta_col])]
    points = {}
    for (subj, state), grp in sub.groupby(["subject_id", "state"]):
        points[(subj, state)] = grp[[k_col, theta_col]].mean(axis=0).to_numpy(dtype=np.float64)
    return points


def make_forest_figure(summary_df: pd.DataFrame, results: list, metric: str, channel: str, mode: str, fig_dir: Path):
    sub_df = summary_df.dropna(subset=[f"delta_median_{metric}", f"ci_low_{metric}", f"ci_high_{metric}"])
    if sub_df.empty:
        return None
    res = next((r for r in results if r.metric == metric), None)
    if res is None:
        return None
    annotation = (
        f"{METRIC_DISPLAY.get(metric, metric)}: {int(res.n_consistent)}/{res.n_subjects} participants Δ>0\n"
        f"group Δ median = {res.delta_median_of_medians:.2f} "
        f"[{res.delta_group_ci[0]:.2f}, {res.delta_group_ci[1]:.2f}]\n"
        f"paired Wilcoxon p = {fmt_p(res.p_wilcoxon_two_sided)}, d_z = {res.dz_aligned:.2f}"
    )
    order = np.argsort(sub_df[f"delta_median_{metric}"].to_numpy())
    sub_df = sub_df.iloc[order]
    return figures.fig2_forest_plot(
        sub_df["subject_id"].tolist(),
        sub_df[f"delta_median_{metric}"].to_numpy(),
        sub_df[f"ci_low_{metric}"].to_numpy(),
        sub_df[f"ci_high_{metric}"].to_numpy(),
        annotation,
        fig_dir / f"fig2_forest_{channel}_{mode}_{metric}",
        xlabel=f"Δ{METRIC_DISPLAY.get(metric, metric)} (window median − Alert baseline)",
    )


def make_fig1(frame_store: dict, subject_id: str, mode: str, points: dict, fig_dir: Path):
    def raw_for(state: str) -> np.ndarray:
        keys = [k for k in frame_store if k.split("_", 2)[0] == subject_id and k.endswith(f"_{state}")]
        if mode in ("easy", "hard"):
            keys = [k for k in keys if f"_{mode}_" in k]
        if not keys:
            return np.zeros(0)
        return np.concatenate([frame_store[k] for k in keys])

    raw_a, raw_f = raw_for("alert"), raw_for("fatigue")
    if raw_a.size < 100 or raw_f.size < 100:
        return None
    fit_a = fit_gamma_mle(raw_a)[:2]
    fit_f = fit_gamma_mle(raw_f)[:2]
    wmean_a = points.get((subject_id, "alert"))
    wmean_f = points.get((subject_id, "fatigue"))
    task_label = mode if mode != "all" else "pooled"
    stem = fig_dir / f"fig1_distribution_shift_{mode}_{subject_id}"
    return figures.fig1_distribution_shift(
        raw_a, raw_f, fit_a, fit_f, wmean_a, wmean_f,
        subject_label=subject_id, task_label=task_label, stem=stem,
        wmean_label="median of windows",
    )


def make_fig3(adf_points, facial_points, adf_supp, facial_supp, args, mode: str, fig_dir: Path):
    from analysis.stats_tests import confidence_ellipse_params

    _, va, vf = _aligned_arrays(adf_points)
    ell_a = confidence_ellipse_params(va, level=args.ellipse_level)
    ell_f = confidence_ellipse_params(vf, level=args.ellipse_level)
    adf_annot = (
        f"SR = {adf_supp['SR']:.2f} (descriptive)\n"
        f"95% CIs {'overlapping' if adf_supp['ellipse_overlapping'] else 'non-overlapping'}\n"
        f"CV(θ): {adf_supp['alert_cv_dim2']*100:.1f}% / {adf_supp['fatigue_cv_dim2']*100:.1f}%"
    ) if adf_supp else "SR = —"
    if facial_points is None:
        return figures.fig3_confidence_ellipses(
            va, vf, ell_a, ell_f, adf_annot,
            None, None, None, None, None,
            fig_dir / f"fig3_confidence_ellipses_{mode}",
        )
    _, fva, fvf = _aligned_arrays(facial_points)
    f_ell_a = confidence_ellipse_params(fva, level=args.ellipse_level)
    f_ell_f = confidence_ellipse_params(fvf, level=args.ellipse_level)
    facial_annot = (
        f"SR = {facial_supp['SR']:.2f} (negative control)\n"
        f"95% CIs {'overlapping' if facial_supp['ellipse_overlapping'] else 'non-overlapping'}\n"
        f"overlap = {facial_supp['ellipse_overlap_frac_of_min']*100:.1f}%"
    )
    return figures.fig3_confidence_ellipses(
        va, vf, ell_a, ell_f, adf_annot,
        fva, fvf, f_ell_a, f_ell_f, facial_annot,
        fig_dir / f"fig3_confidence_ellipses_{mode}",
    )


def make_fig5(loso_rows: list[dict], mode: str, fig_dir: Path):
    rows = [r for r in loso_rows if r["task_mode"] == mode]
    if not rows:
        return None
    order = ["Delta features", "Absolute features", "Facial Δ features"]
    rows = sorted(rows, key=lambda r: order.index(r["condition"]) if r["condition"] in order else 99)
    labels = {"Delta features": "Δ features", "Absolute features": "Absolute", "Facial Δ features": "Facial Δ"}
    return figures.fig5_loso_bars(
        [labels.get(r["condition"], r["condition"]) for r in rows],
        [r["accuracy"] for r in rows],
        annotation=f"{mode}: window-level linear SVM,\nleave-one-subject-out",
        stem=fig_dir / f"fig5_loso_svm_{mode}",
        chance=0.5,
        colors=["#2E86AB", "#7A7A7A", "#A23B72"],
    )


# ──────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────


def build_report(
    delta_df: pd.DataFrame,
    supp_df: pd.DataFrame,
    loso_df: pd.DataFrame,
    args,
    modes_analysed: list[str],
    notes: list[str],
    facial_available: bool,
) -> str:
    lines: list[str] = []
    ap = lines.append
    ap("# 核心实验验证报告（plan v3：Δθ 框架 + 三重判据）")
    ap("")
    ap("生成脚本：`scripts/verify_h1_h2_core.py` ｜ 方案来源：导师 20260831 终审版")
    ap("")
    ap("**分析单元：逐 256 帧滑动窗口的 Gamma 参数（W=256, S=128）**；"
       "Δθ = 窗口 θ̂ − 该被试 Alert 窗口 θ 中位数（基线）；被试级统计量 = 该被试 Fatigue 窗口 Δθ 的中位数。")
    ap("**核心证据 = θ 的系统性上升与方向一致性；k 方向个体依赖是预期发现（『稳定性丧失』叙事），不参与门控。**")
    ap("")
    ap(f"- H1 判据：配对 Wilcoxon p < {args.p_threshold} 且 d_z > {args.dz_threshold}（方向一致为前提）")
    ap(f"- H2 判据：方向一致率 ≥ {args.min_consistent}/20（Δθ>0 的被试数）")
    ap(f"- 阴性对照判据：面部方向一致率 < {args.facial_consistency_max*100:.0f}% 且配对检验不显著（预期随机）")
    ap("")

    ap("## 实验二｜H1 + H2：θ 的系统性上升与方向一致（ADF 通道）")
    ap("")
    if delta_df.empty:
        ap("(无有效数据)")
    else:
        ap("| 任务模式 | 指标 | Alert 中位数 | Fatigue 中位数 | Δ 中位数 [95% CI] | 配对 p (双侧) | d_z† [95% CI] | 单样本 p | 方向一致 | H1 | H2 |")
        ap("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in delta_df.iterrows():
            if r["channel"] != "adf":
                continue
            ap(
                f"| {r['task_mode']} | {METRIC_DISPLAY.get(r['metric'], r['metric'])} "
                f"| {r['alert_median_of_medians']:.2f} | {r['fatigue_median_of_medians']:.2f} "
                f"| {r['delta_median_of_medians']:.2f} [{r['delta_group_ci_low']:.2f}, {r['delta_group_ci_high']:.2f}] "
                f"| {fmt_p(r['p_wilcoxon_two_sided'])} | {r['cohen_dz_aligned']:.2f} [{r['dz_ci_low']:.2f}, {r['dz_ci_high']:.2f}] "
                f"| {fmt_p(r['p_single_sample'])} | {int(r['n_consistent'])}/{int(r['n_subjects'])} "
                f"| **{r['gate_h1']}** | **{r['gate_h2']}** |"
            )
        ap("")
        ap("† d_z 按预期方向对齐（正值 = 符合 θ↑ 预期）。k/σ/IQR 行仅描述性报告，不参与门控。")

    if facial_available and not delta_df.empty and (delta_df["channel"] == "facial").any():
        ap("")
        ap("## 实验三｜面部特征阴性对照（Δ 框架）")
        ap("")
        ap("| 任务模式 | 指标 | 配对 p (双侧) | d_z | 方向一致 | 一致率 | 判定 |")
        ap("|---|---|---|---|---|---|---|")
        for _, r in delta_df.iterrows():
            if r["channel"] != "facial":
                continue
            ap(
                f"| {r['task_mode']} | {METRIC_DISPLAY.get(r['metric'], r['metric'])} "
                f"| {fmt_p(r['p_wilcoxon_two_sided'])} | {r['cohen_dz_aligned']:.2f} "
                f"| {int(r['n_consistent'])}/{int(r['n_subjects'])} | {r['consistency']*100:.0f}% "
                f"| **{r['gate']}** |"
            )

    if not supp_df.empty:
        ap("")
        ap("## 补充｜紧凑性与状态分离（描述性，非门控；对应图3）")
        ap("")
        ap("| 任务模式 | 通道 | CV dim1 (A/F) | CV dim2 (A/F) | SR | SR 置换 p | 椭圆重叠率 |")
        ap("|---|---|---|---|---|---|---|")
        for _, r in supp_df.iterrows():
            cv1 = f"{r['alert_cv_dim1']*100:.1f}% / {r['fatigue_cv_dim1']*100:.1f}%" if np.isfinite(r["alert_cv_dim1"]) else "n/a"
            cv2 = f"{r['alert_cv_dim2']*100:.1f}% / {r['fatigue_cv_dim2']*100:.1f}%" if np.isfinite(r["alert_cv_dim2"]) else "n/a"
            ap(
                f"| {r['task_mode']} | {r['channel']} | {cv1} | {cv2} "
                f"| {r['SR']:.2f} | {fmt_p(r['SR_perm_p'])} | {r['ellipse_overlap_frac_of_min']*100:.1f}% |"
            )

    if loso_df is not None and not loso_df.empty:
        ap("")
        ap("## 实验五｜LOSO 跨个体迁移性（窗口级线性 SVM，留一被试）")
        ap("")
        ap("| 任务模式 | 特征条件 | LOSO 准确率 | 折间 SD | 混淆矩阵 TN/FP/FN/TP | 窗口数 |")
        ap("|---|---|---|---|---|---|")
        for _, r in loso_df.iterrows():
            ap(
                f"| {r['task_mode']} | {r['condition']} | {r['accuracy']*100:.1f}% "
                f"| ±{r['fold_accuracy_std']*100:.1f}% "
                f"| {int(r['cm_tn'])}/{int(r['cm_fp'])}/{int(r['cm_fn'])}/{int(r['cm_tp'])} | {int(r['n_windows'])} |"
            )
        ap("")
        ap("判读：Δ 特征应显著高于绝对特征与面部 Δ 特征（导师预期 Δ≥85%、绝对 60–70%、面部 ≈50%）。")

    ap("")
    ap("## 结论核对")
    ap("")
    for mode in modes_analysed:
        ap(f"### 任务模式 = {mode}")
        th = delta_df[(delta_df.task_mode == mode) & (delta_df.channel == "adf") & (delta_df.metric == "theta")] if not delta_df.empty else pd.DataFrame()
        if th.empty:
            ap("- 数据不足，未判定。")
            continue
        row = th.iloc[0]
        ap(f"- H1（θ↑ p<0.001 且 d_z>1.5）：{'✅ 成立' if row['gate_h1'] == 'PASS' else '❌ 未达标'}")
        ap(f"- H2（方向一致率 ≥ {args.min_consistent}/20）：{'✅ 成立' if row['gate_h2'] == 'PASS' else '❌ 未达标'}（实际 {int(row['n_consistent'])}/{int(row['n_subjects'])}）")
        face = delta_df[(delta_df.task_mode == mode) & (delta_df.channel == "facial")] if not delta_df.empty else pd.DataFrame()
        if not face.empty:
            gates = face["gate"].tolist()
            ap(f"- 阴性对照（面部方向随机）：{'✅ 符合预期' if all(g.startswith('PASS') for g in gates) else '⚠️ 与预期不符，请人工核查'}")
        ap("")

    if notes:
        ap("## 备注")
        ap("")
        for n in notes:
            ap(f"- {n}")
        ap("")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    np.random.seed(args.seed)
    set_nature_rc()

    results_dir = Path(args.results_dir)
    table_path = results_dir / "gamma_params_table.csv"
    if not table_path.exists():
        raise SystemExit(f"missing {table_path}; run scripts/extract_gamma_params(.txt).py first")
    df = pd.read_csv(table_path, dtype={"subject_id": str})
    if "iqr" not in df.columns:
        raise SystemExit("gamma_params_table.csv lacks the 'iqr' column — re-run the extraction (plan v3)")
    print(f"Parameter table : {table_path} ({len(df)} windows)")

    out_dir = Path(args.output_dir)
    stats_dir = out_dir / "stats"
    fig_dir = out_dir / "figures"
    stats_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    mode_column = "task_type"
    if args.task_modes:
        modes = list(args.task_modes)
    else:
        modes = sorted(set(df["task_type"].unique().tolist()) - {"all"}) + ["all"]

    facial_df = None
    facial_available = False
    if not args.skip_negative_control:
        facial_path = results_dir / "facial_pca_window_features.csv"
        if facial_path.exists():
            facial_df = pd.read_csv(facial_path, dtype={"subject_id": str})
            if args.fc_subjects > 0:
                keep = sorted(facial_df["subject_id"].unique())[: args.fc_subjects]
                facial_df = facial_df[facial_df["subject_id"].isin(keep)]
                print(f"Negative control: STAGED run on first {len(keep)} subjects (plan v3 分步执行)")
            print(f"Negative control: facial PCA features loaded ({len(facial_df)} windows)")
            facial_available = True
        else:
            print("Negative control: no facial_pca_window_features.csv — skipping facial channel")

    frame_store: dict = {}
    npz_path = results_dir / "frame_deviations.npz"
    if npz_path.exists():
        with np.load(npz_path) as data:
            frame_store = {k: data[k] for k in data.files}

    gaipat_df = None
    gaipat_path = Path(args.gaipat_table) if args.gaipat_table else results_dir / "gaipat_gamma_params_table.csv"
    if gaipat_path.exists():
        gaipat_df = pd.read_csv(gaipat_path, dtype={"subject_id": str})
        print(f"Boundary condition: GAIPAT table loaded ({len(gaipat_df)} windows)")

    expected_dirs = {"theta": "increase", "sigma": "increase", "iqr": "increase", "k": "none"}
    delta_rows: list[dict] = []
    summary_frames: list[pd.DataFrame] = []
    supp_rows: list[dict] = []
    loso_rows: list[dict] = []
    points_store: dict[str, dict] = {}
    notes: list[str] = []
    modes_analysed: list[str] = []

    all_modes = list(modes)
    if gaipat_df is not None:
        all_modes.append("gaipat")

    for mode in all_modes:
        src_df = gaipat_df if mode == "gaipat" else df
        print(f"\n=== Task mode: {mode} ===")

        # ---- Experiment 2: Δ framework on the ADF channel ----
        results, summary_df = delta_channel_analysis(
            src_df, mode, "adf", ADF_METRICS, expected_directions=expected_dirs,
            n_boot=args.n_boot, n_boot_subject=args.n_boot_subject, seed=args.seed,
            mode_column=mode_column,
        )
        if not results:
            print("  [skip] fewer than 3 paired subjects — mode ignored")
            continue
        for r in results:
            if r.metric == "theta":
                r.gate_h1 = gates_h1_theta(r, args.p_threshold, args.dz_threshold)
                r.gate_h2 = gate_h2_consistency(r, args.min_consistent)
                r.gate = "PASS" if r.gate_h1 == "PASS" and r.gate_h2 == "PASS" else "FAIL"
            else:
                r.gate = "descriptive"
            delta_rows.append(r.as_dict())
        summary_frames.append(summary_df)
        theta_res = next(r for r in results if r.metric == "theta")
        print(f"  θ: {theta_res.baseline_median_of_medians:.2f} → {theta_res.fatigue_median_of_medians:.2f} "
              f"| paired p = {fmt_p(theta_res.p_wilcoxon_two_sided)}, d_z = {theta_res.dz_aligned:.2f} "
              f"| consistent {theta_res.n_consistent}/{theta_res.n_subjects} "
              f"| H1 {theta_res.gate_h1}, H2 {theta_res.gate_h2}")
        modes_analysed.append(mode)

        points_store[mode] = subject_mean_points(src_df, mode, "k_hat", "theta_hat", mode_column)
        subjects, va, vf = _aligned_arrays(points_store[mode])

        # ---- Experiment 3: facial Δ control ----
        facial_points = None
        facial_supp = None
        f_results, f_summary = [], pd.DataFrame()
        if facial_df is not None:
            f_results, f_summary = delta_channel_analysis(
                facial_df, mode, "facial", FACIAL_METRICS,
                expected_directions={"pc1": "none", "pc2": "none"},
                n_boot=args.n_boot, n_boot_subject=args.n_boot_subject, seed=args.seed,
                mode_column=mode_column,
            )
            if f_results:
                for r in f_results:
                    r.gate = gate_facial_control(r, args.facial_consistency_max)
                    delta_rows.append(r.as_dict())
                summary_frames.append(f_summary)
                facial_points = subject_mean_points(facial_df, mode, "pc1", "pc2", mode_column)
                f_subj, fva, fvf = _aligned_arrays(facial_points)
                if len(f_subj) >= 3:
                    facial_supp = evaluate_channel(fva, fvf, n_perm=args.n_perm,
                                                   ellipse_level=args.ellipse_level, seed=args.seed)
                    facial_supp.update({"task_mode": mode, "channel": "facial"})
                    supp_rows.append(facial_supp)
                cons = [r.consistency for r in f_results]
                print(f"  facial Δ consistency: PC1 {cons[0]*100:.0f}%, PC2 {cons[1]*100:.0f}% "
                      f"(expected < {args.facial_consistency_max*100:.0f}%)")

        # ---- supplementary compactness (descriptive) ----
        adf_supp = None
        if not args.skip_supplementary and len(subjects) >= 3:
            adf_supp = evaluate_channel(va, vf, n_perm=args.n_perm,
                                        ellipse_level=args.ellipse_level, seed=args.seed)
            adf_supp.update({"task_mode": mode, "channel": "adf"})
            supp_rows.append(adf_supp)

        # ---- Experiment 5: LOSO Δ-SVM ----
        conditions = build_loso_conditions(src_df, facial_df, mode, mode_column)
        for cond_name, (X, y, s) in conditions.items():
            svm = loso_window_svm(X, y, s, seed=args.seed)
            svm.update({"task_mode": mode, "condition": cond_name})
            loso_rows.append(svm)
            print(f"  [LOSO SVM] {cond_name}: {svm['accuracy']*100:.1f}% "
                  f"(±{svm['fold_accuracy_std']*100:.1f}%, n={svm['n_windows']} windows)")

        # ---- figures ----
        if not args.skip_figures:
            med = None
            if len(subjects) >= 3:
                diffs = vf - va
                md = diffs.mean(axis=0)
                scale = np.linalg.norm(md)
                d = np.linalg.norm(diffs - md, axis=1) / scale if scale > 0 else np.zeros(len(subjects))
                med = subjects[int(np.argmin(d))]
            if med is not None and frame_store:
                p = make_fig1(frame_store, med, mode, points_store[mode], fig_dir)
                if p:
                    print(f"  [fig] {Path(p[0]).name}")
            for metric in ADF_METRICS:
                p = make_forest_figure(summary_df, results, metric, "adf", mode, fig_dir)
                if p and metric == "theta":
                    print(f"  [fig] {Path(p[0]).name}")
            if facial_points is not None and not f_summary.empty:
                for metric in FACIAL_METRICS:
                    p = make_forest_figure(f_summary, f_results, metric, "facial", mode, fig_dir)
                    if p and metric == "pc1":
                        print(f"  [fig] {Path(p[0]).name}")
            p = make_fig3(points_store[mode], facial_points, adf_supp, facial_supp, args, mode, fig_dir)
            if p:
                print(f"  [fig] {Path(p[0]).name}")
            p = make_fig5(loso_rows, mode, fig_dir)
            if p:
                print(f"  [fig] {Path(p[0]).name}")

    delta_df = pd.DataFrame(delta_rows)
    supp_df = pd.DataFrame(supp_rows)
    loso_df = pd.DataFrame(loso_rows)
    summary_all = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()

    if delta_df.empty:
        raise SystemExit("no analysable data: need >=3 subjects with both states")

    delta_df.to_csv(stats_dir / "delta_tests.csv", index=False, float_format="%.6g")
    summary_all.to_csv(stats_dir / "delta_subject_summary.csv", index=False, float_format="%.6f")
    if not supp_df.empty:
        supp_df.to_csv(stats_dir / "supplementary_compactness.csv", index=False, float_format="%.6g")
    if not loso_df.empty:
        loso_df.to_csv(stats_dir / "loso_svm_results.csv", index=False, float_format="%.6g")

    extraction_summary = None
    es_path = results_dir / "extraction_summary.json"
    if es_path.exists():
        extraction_summary = json.loads(es_path.read_text(encoding="utf-8"))
    if extraction_summary and extraction_summary.get("n_windows_nan_fit"):
        notes.append(f"{extraction_summary['n_windows_nan_fit']} 个窗口 Gamma 拟合失败（NaN），已从所有统计中剔除。")
    notes.append("Δθ 森林图的每被试 95% CI 为该被试 Fatigue 窗口 Δθ 的 bootstrap 中位数置信区间。")
    notes.append("紧凑性/SR/椭圆为描述性指标（方案 v3 中不作为门控），保留用于可区分性图示（图3）。")
    if gaipat_df is not None:
        notes.append("GAIPAT 边界分析基于窗口级表；GAIPAT 无面部通道。")

    report = build_report(delta_df, supp_df, loso_df, args, modes_analysed, notes, facial_available)
    report_path = stats_dir / "core_experiment_report.md"
    report_path.write_text(report, encoding="utf-8")

    (stats_dir / "all_results.json").write_text(
        json.dumps(
            {
                "delta_tests": delta_rows,
                "loso_svm": loso_rows,
                "modes": modes_analysed,
                "config": {
                    "p_threshold": args.p_threshold,
                    "dz_threshold": args.dz_threshold,
                    "min_consistent": args.min_consistent,
                    "facial_consistency_max": args.facial_consistency_max,
                    "n_boot": args.n_boot,
                    "n_boot_subject": args.n_boot_subject,
                    "n_perm": args.n_perm,
                    "seed": args.seed,
                },
            },
            indent=2,
            ensure_ascii=False,
            default=float,
        ),
        encoding="utf-8",
    )

    print("\n=== Verdict summary ===")
    for mode in modes_analysed:
        th = delta_df[(delta_df.task_mode == mode) & (delta_df.channel == "adf") & (delta_df.metric == "theta")]
        if th.empty:
            continue
        row = th.iloc[0]
        print(f"  {mode:>8s}: H1(θ↑) {row['gate_h1']} | H2(≥{args.min_consistent}/20) {row['gate_h2']} "
              f"| consistent {int(row['n_consistent'])}/{int(row['n_subjects'])}")
    print(f"\nReport : {report_path.resolve()}")
    print(f"Tables : {stats_dir.resolve()}")
    print(f"Figures: {fig_dir.resolve()}")


if __name__ == "__main__":
    main()
