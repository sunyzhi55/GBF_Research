#!/usr/bin/env python
"""Evaluation-rigor metrics for the cross-subject operator (supervisor 20261016):
GAIPAT protocol check + pooled confusion matrices + subject-level bootstrap CIs
+ window-length sensitivity, on BOTH FatigueGuard and GAIPAT.

  * protocol check  : verify/document the GAIPAT loader mapping (label 1=focused ->
                      high-focus, 0=distracted -> low-focus, 2/3 discarded), unit
                      (deviation_cm), fps assumption, window grids, and the construct
                      boundary (distraction != fatigue-induced low focus).
  * confusion matrix: pooled 2x2 (true high/low x pred high/low) over all LOSO
                      held-out folds, + per-class recall/precision/F1/balanced acc.
  * statistical unit: SUBJECT-level macro mean/median accuracy + macro AUC are
                      PRIMARY (each held-out subject counts equally — "average
                      performance on a new subject"); pooled window accuracy is
                      SECONDARY (overlapping windows over-weight window-rich subjects).
  * confidence int. : macro bootstrap 95% CI for the subject-level macro accuracy
                      (primary); SUBJECT-level cluster bootstrap 95% CI for the
                      pooled accuracy (secondary). Window-level binomial CIs are
                      invalid (pseudo-replication).
  * window sens.    : rebuild the time-domain operator at several window grids
                      (FatigueGuard from frame_deviations.npz; GAIPAT from the
                      existing per-grid feature tables), INCLUDING non-overlapping
                      grids (stride = window) as an overlap sensitivity, and show
                      the time-domain carrier conclusion is robust to window length.
  * pass lines      : GAIPAT time subject-macro >= 85%; FatigueGuard time
                      subject-macro must not drop > 5pp below its pooled accuracy
                      (supervisor 20261120; pooled reference 83.7%).

Confusion/CI need only the per-window feature tables (present locally); window
sensitivity for FatigueGuard uses the raw drift npz (present locally); extra GAIPAT
grids beyond the stored ones require the server (--gaipat-grid can be repeated).

Inputs : --features (FG n19), --gaipat-grid name=path (repeatable),
         --results-dir (frame_deviations.npz), --include-subjects
Outputs: eval_confusion_ci.csv, eval_window_sensitivity.csv, eval_summary.json,
         eval_metrics_summary.md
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

from analysis import focus_eval as fe  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402

TIME_COLS = ["sigma", "iqr", "theta", "k"]
SUBSET_COLS = {
    "time": TIME_COLS,
    "all": TIME_COLS + ["abs_ULF", "abs_LF", "abs_MF", "abs_TOTAL", "abs_NOISE",
                        "LF_frac", "MF_frac", "d_alert_abs", "d_alert_norm"],
    "sigma": ["sigma"], "iqr": ["iqr"], "theta": ["theta"], "k": ["k"],
    "norm_spectral": ["LF_frac", "MF_frac"], "d_alert_norm": ["d_alert_norm"],
}
WINDOW_SUBSETS = ["time", "sigma", "iqr", "theta", "k"]
FG_GRIDS = [(128, 64), (256, 128), (512, 256), (128, 128), (256, 256), (512, 512)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GAIPAT protocol check + confusion + CI + window sensitivity")
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--gaipat-grid", type=str, action="append", default=[],
                   help="name=path to a GAIPAT per-window feature table (repeatable), "
                        "e.g. 128_64=outputs/.../cross_dataset/gaipat_operator_features.csv")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction",
                   help="dir holding frame_deviations.npz (FatigueGuard window sensitivity)")
    p.add_argument("--include-subjects", type=str, default=None)
    p.add_argument("--window-grids", type=str, default="128,64;256,128;512,256;128,128;256,256;512,512",
                   help="FatigueGuard window grids as W,S;W,S;... (stride=window entries are the "
                        "non-overlapping overlap sensitivity)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/eval_metrics")
    return p.parse_args()


def _cols_present(feat: pd.DataFrame, cols: list[str]) -> list[str]:
    return [c for c in cols if c in feat.columns]


def _run_confusion_ci(feat: pd.DataFrame, dataset: str, grid: str, n_boot: int, seed: int) -> list[dict]:
    rows = []
    for name, cols in SUBSET_COLS.items():
        cols = _cols_present(feat, cols)
        if not cols:
            continue
        r = fe.eval_subset(feat, cols, "all", n_boot=n_boot, seed=seed)
        if not r:
            continue
        c = r["confusion_counts"]
        rows.append({
            "dataset": dataset, "grid": grid, "subset": name, "n_features": len(cols),
            "n_windows": r["n_windows"], "n_subjects": r["n_subjects"],
            # primary unit: subject-level macro statistics + macro bootstrap CI
            "subj_macro_acc": r["subject_macro_accuracy"],
            "subj_median_acc": r["subject_median_accuracy"],
            "subj_macro_auc": r["subject_macro_auc"],
            "n_auc_subjects": r["n_auc_subjects"],
            "macro_ci_low": r["macro_ci_low"], "macro_ci_high": r["macro_ci_high"],
            # secondary unit: pooled window statistics + cluster bootstrap CI
            "accuracy": r["accuracy"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "pooled_auc": r["pooled_auc"],
            "balanced_accuracy": r["balanced_accuracy"],
            "recall_high": r["recall_high"], "recall_low": r["recall_low"],
            "precision_high": r["precision_high"], "precision_low": r["precision_low"],
            "f1_high": r["f1_high"], "f1_low": r["f1_low"],
            "tn_hh": c["true_high_pred_high"], "fp_hl": c["true_high_pred_low"],
            "fn_lh": c["true_low_pred_high"], "tp_ll": c["true_low_pred_low"],
        })
    return rows


def pass_line_checks(ci: pd.DataFrame) -> dict:
    """Supervisor pass lines (20261120) on the PRIMARY (subject-macro) statistic.

    * GAIPAT time subject-macro accuracy >= 85% (primary grid 256/128 preferred).
    * FatigueGuard time subject-macro must not drop > 5pp below the pooled time
      accuracy of the same run (published pooled reference: 83.7% -> floor 78.7%).
    """
    def _row(dataset: str, grid: str | None = None):
        m = (ci.dataset == dataset) & (ci.subset == "time")
        if grid is not None:
            m &= ci.grid == grid
        sel = ci[m]
        if sel.empty and grid is not None:
            sel = ci[(ci.dataset == dataset) & (ci.subset == "time")]
        return sel.iloc[0] if len(sel) else None

    fg = _row("FatigueGuard", "256/128")
    if fg is None:
        fg_check = {"status": "missing"}
    else:
        drop_pp = float((fg["accuracy"] - fg["subj_macro_acc"]) * 100)
        fg_check = {"status": "ok", "grid": str(fg["grid"]),
                    "pooled_accuracy": float(fg["accuracy"]),
                    "subject_macro_accuracy": float(fg["subj_macro_acc"]),
                    "drop_pp": drop_pp, "max_drop_pp": 5.0,
                    "criterion": "FG time 被试级宏平均较池化窗级下降 <= 5pp（池化参考 83.7% -> 下限 78.7%）",
                    "pass": bool(drop_pp <= 5.0)}
    ga = _row("GAIPAT", "256/128")
    if ga is None:
        ga_check = {"status": "missing"}
    else:
        macro = float(ga["subj_macro_acc"])
        ga_check = {"status": "ok", "grid": str(ga["grid"]),
                    "subject_macro_accuracy": macro, "threshold": 0.85,
                    "criterion": "GAIPAT time 被试级宏平均 >= 85%",
                    "pass": bool(np.isfinite(macro) and macro >= 0.85)}
    return {"fg_time": fg_check, "gaipat_time": ga_check}


def gaipat_protocol_check(gaipat_tables: dict, summary_json: Path | None) -> dict:
    """Verify/document the GAIPAT loader protocol against the stored products."""
    proto = {
        "dataset": "GAIPAT (public)",
        "file_pattern": "{subject}_{task}_{step}_{event}_{block}_{label}.jsonl",
        "label_mapping": {"1": "focused -> high-focus (alert)", "0": "distracted -> low-focus (fatigue)",
                          "2,3": "discarded"},
        "core_signal": "deviation_cm (gaze-target deviation, centimetres)",
        "fps_assumption": 30.0,
        "fps_note": "fps affects frequency bands only; the time-domain operator (sigma/IQR/theta) is fps-independent",
        "construct": "distraction (focused/distracted), NOT fatigue-induced low focus -> cross-dataset "
                     "transfer tests the operator under a related-but-different construct",
        "window_grids": sorted(gaipat_tables.keys()),
        "same_operator_as_FatigueGuard": True,
    }
    if summary_json and summary_json.exists():
        cfg = json.load(open(summary_json, encoding="utf-8")).get("config", {})
        proto["primary_grid_config"] = {k: cfg.get(k) for k in ("window_size", "stride", "fps", "per_sample_norm")}
    checks = []
    for name, feat in gaipat_tables.items():
        states = sorted(feat["state"].unique().tolist())
        checks.append({
            "grid": name,
            "states_present": states,
            "states_only_01_mapped": states == [fo.ALERT, fo.FATIGUE],
            "n_subjects": int(feat.subject_id.nunique()),
            "n_windows": int(len(feat)),
            "n_high": int((feat.state == fo.ALERT).sum()),
            "n_low": int((feat.state == fo.FATIGUE).sum()),
            "state_balanced_within_10pct": abs((feat.state == fo.ALERT).mean() - 0.5) < 0.10,
        })
    proto["per_grid_checks"] = checks
    return proto


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    included = fo.load_subject_inclusion(args.include_subjects) if args.include_subjects else None
    fg = pd.read_csv(args.features, dtype={"subject_id": str})
    if included is not None:
        fg = fg[fg.subject_id.isin(included)]
    print(f"FatigueGuard features: {len(fg)} windows | {fg.subject_id.nunique()} subjects")

    gaipat_tables = {}
    for spec in args.gaipat_grid:
        name, _, path = spec.partition("=")
        if Path(path).exists():
            gaipat_tables[name] = pd.read_csv(path, dtype={"subject_id": str})
            print(f"GAIPAT[{name}]: {len(gaipat_tables[name])} windows | "
                  f"{gaipat_tables[name].subject_id.nunique()} subjects")

    # ---- A. GAIPAT protocol check ----
    sum_json = None
    if gaipat_tables:
        first = sorted(gaipat_tables)[0]
        cand = Path(args.gaipat_grid[0].partition("=")[2]).parent / "cross_dataset_summary.json"
        sum_json = cand if cand.exists() else None
    protocol = gaipat_protocol_check(gaipat_tables, sum_json) if gaipat_tables else {}
    if protocol:
        for c in protocol["per_grid_checks"]:
            print(f"  protocol[{c['grid']}]: states={c['states_present']} only01={c['states_only_01_mapped']} "
                  f"subj={c['n_subjects']} high/low={c['n_high']}/{c['n_low']} balanced={c['state_balanced_within_10pct']}")

    # ---- B. confusion + CI on the stored per-grid tables ----
    ci_rows = _run_confusion_ci(fg, "FatigueGuard", "256/128", args.n_boot, args.seed)
    for name, feat in gaipat_tables.items():
        ci_rows += _run_confusion_ci(feat, "GAIPAT", name.replace("_", "/"), args.n_boot, args.seed)
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(out / "eval_confusion_ci.csv", index=False, float_format="%.6g")
    print(f"\nConfusion+CI rows: {len(ci)}")
    for _, r in ci[ci.subset.isin(["time", "all", "sigma", "k"])].iterrows():
        print(f"  [{r.dataset:>12s} {r.grid:>7s} | {r.subset:>5s}] subj-macro={r.subj_macro_acc*100:.1f}% "
              f"CI[{r.macro_ci_low*100:.1f},{r.macro_ci_high*100:.1f}] AUC={r.subj_macro_auc:.3f} | "
              f"pooled={r.accuracy*100:.1f}% CI[{r.ci_low*100:.1f},{r.ci_high*100:.1f}] "
              f"recall hi/lo={r.recall_high*100:.0f}/{r.recall_low*100:.0f}")

    # ---- C. window-length sensitivity ----
    ws_rows = []
    npz = Path(args.results_dir) / "frame_deviations.npz"
    grids = [tuple(int(x) for x in g.split(",")) for g in args.window_grids.split(";")]
    if npz.exists():
        with np.load(npz) as z:
            store = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
        if included is not None:
            store = {k: v for k, v in store.items() if k.split("_")[0] in included}
        for (W, S) in grids:
            feat = fe.rebuild_time_features(store, W, S)
            for name in WINDOW_SUBSETS:
                cols = _cols_present(feat, SUBSET_COLS[name])
                r = fe.eval_subset(feat, cols, "all", n_boot=args.n_boot, seed=args.seed)
                if r:
                    ws_rows.append({"dataset": "FatigueGuard", "window": W, "stride": S,
                                    "overlap": S < W, "subset": name,
                                    "n_windows": r["n_windows"],
                                    "subj_macro_acc": r["subject_macro_accuracy"],
                                    "subj_median_acc": r["subject_median_accuracy"],
                                    "subj_macro_auc": r["subject_macro_auc"],
                                    "macro_ci_low": r["macro_ci_low"], "macro_ci_high": r["macro_ci_high"],
                                    "accuracy": r["accuracy"],
                                    "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                    "balanced_accuracy": r["balanced_accuracy"]})
            print(f"  FG window {W}/{S} ({'overlap' if S < W else 'NON-overlap'}): rebuilt {len(feat)} windows")
    for name, feat in gaipat_tables.items():
        W, S = (int(x) for x in name.split("_"))
        for sub in WINDOW_SUBSETS + ["all"]:
            cols = _cols_present(feat, SUBSET_COLS.get(sub, []))
            if not cols:
                continue
            r = fe.eval_subset(feat, cols, "all", n_boot=args.n_boot, seed=args.seed)
            if r:
                ws_rows.append({"dataset": "GAIPAT", "window": W, "stride": S,
                                "overlap": S < W, "subset": sub,
                                "n_windows": r["n_windows"],
                                "subj_macro_acc": r["subject_macro_accuracy"],
                                "subj_median_acc": r["subject_median_accuracy"],
                                "subj_macro_auc": r["subject_macro_auc"],
                                "macro_ci_low": r["macro_ci_low"], "macro_ci_high": r["macro_ci_high"],
                                "accuracy": r["accuracy"],
                                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                "balanced_accuracy": r["balanced_accuracy"]})
    ws = pd.DataFrame(ws_rows)
    ws.to_csv(out / "eval_window_sensitivity.csv", index=False, float_format="%.6g")
    print(f"Window-sensitivity rows: {len(ws)}")

    # ---- D. summary + markdown ----
    pass_lines = pass_line_checks(ci)
    summary = {"config": vars(args), "protocol_check": protocol,
               "statistical_unit": ("主=被试级宏平均/中位准确率 + 宏平均 AUC + macro bootstrap CI（每被试等权，"
                                    "回答新被试的平均表现）；辅=池化窗级 accuracy + cluster bootstrap CI"
                                    "（重叠窗使窗多被试权重偏大）。"),
               "confusion_ci": ci.to_dict("records"), "window_sensitivity": ws.to_dict("records"),
               "pass_lines": pass_lines,
               "note": ("混淆矩阵=全部 LOSO held-out 折池化 2x2（行=真、列=判）；主 CI=被试级 macro bootstrap"
                        "（均匀重采样被试准确率），辅 CI=被试级 cluster bootstrap（重采样被试后池化其窗）；"
                        "窗级二项 CI 无效（伪重复）。窗长敏感性=同一冻结算子在多窗网格重跑，含 stride=window "
                        "的非重叠窗对照（overlap=False），验证时域载体结论不依赖窗长与窗重叠。"
                        "合格线（导师 20261120）：GAIPAT time 被试级宏平均≥85%；FG time 被试级宏平均较池化下降≤5pp。"
                        "GAIPAT 协议核对确认标签映射/单位/构念边界。")}
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    _write_markdown(out, protocol, ci, ws, pass_lines)
    for name, chk in pass_lines.items():
        if chk.get("status") == "ok":
            print(f"  pass-line[{name}]: {'PASS' if chk['pass'] else 'FAIL'} ({chk['criterion']})")
        else:
            print(f"  pass-line[{name}]: missing (对应数据集/网格未提供)")
    print(f"\nOutputs written to: {out.resolve()}")


def _write_markdown(out: Path, protocol: dict, ci: pd.DataFrame, ws: pd.DataFrame,
                    pass_lines: dict) -> None:
    L = ["# 评估严谨性补充：GAIPAT 协议核对 / 混淆矩阵 / 置信区间 / 窗长与非重叠敏感性", "",
         "> **统计单元（导师 20261120）：被试级宏平均为主、池化窗级为辅。**"
         "每被试 LOSO 准确率等权平均（宏平均）回答\"新被试的平均表现\"；"
         "池化窗级准确率受窗重叠影响、窗多被试权重偏大，仅作辅助口径。", ""]
    if protocol:
        L += ["## 1. GAIPAT 协议核对", "",
              f"- 文件模式：`{protocol['file_pattern']}`",
              f"- 标签映射：{protocol['label_mapping']}",
              f"- 核心信号：{protocol['core_signal']}；fps 假设 {protocol['fps_assumption']}（{protocol['fps_note']}）",
              f"- 构念边界：{protocol['construct']}",
              f"- 窗网格：{protocol['window_grids']}；与 FatigueGuard 同一冻结算子：{protocol['same_operator_as_FatigueGuard']}",
              "", "| 网格 | 状态 | 仅0/1映射 | 被试 | 窗数 | 高/低 | 状态平衡(±10%) |", "|---|---|---|---|---|---|---|"]
        for c in protocol["per_grid_checks"]:
            L.append(f"| {c['grid']} | {c['states_present']} | {c['states_only_01_mapped']} | {c['n_subjects']} | "
                     f"{c['n_windows']} | {c['n_high']}/{c['n_low']} | {c['state_balanced_within_10pct']} |")
        L.append("")
    L += ["## 2. LOSO 主表：被试级宏平均（主）+ 池化窗级（辅）+ 混淆矩阵", "",
          "| 数据集 | 网格 | subset | 被试宏平均 | 宏平均95%CI | 被试中位 | 宏平均AUC | 池化准确率(辅) | 池化95%CI(辅) | 平衡准确率 | recall 高/低 | 混淆[hh,hl,lh,ll] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in ci.iterrows():
        L.append(f"| {r.dataset} | {r.grid} | {r.subset} | {r.subj_macro_acc*100:.1f}% | "
                 f"[{r.macro_ci_low*100:.1f}, {r.macro_ci_high*100:.1f}] | {r.subj_median_acc*100:.1f}% | "
                 f"{r.subj_macro_auc:.3f} | {r.accuracy*100:.1f}% | "
                 f"[{r.ci_low*100:.1f}, {r.ci_high*100:.1f}] | {r.balanced_accuracy*100:.1f}% | "
                 f"{r.recall_high*100:.0f}/{r.recall_low*100:.0f} | [{r.tn_hh},{r.fp_hl},{r.fn_lh},{r.tp_ll}] |")
    L += ["", "> 宏平均 CI = macro bootstrap（均匀重采样被试准确率）；池化 CI = cluster bootstrap"
          "（重采样被试后池化其窗）。单类别被试不计入宏平均 AUC（n_auc_subjects 见 CSV），其准确率仍计入宏平均。", ""]
    L += ["## 3. 窗长与非重叠窗敏感性（同一冻结算子，多窗网格）", "",
          "| 数据集 | 窗/步 | 重叠 | subset | 窗数 | 被试宏平均 | 宏平均95%CI | 池化准确率(辅) | 池化95%CI(辅) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ws.iterrows():
        L.append(f"| {r.dataset} | {r.window}/{r.stride} | {'是' if r.overlap else '否(非重叠)'} | {r.subset} | "
                 f"{r.n_windows} | {r.subj_macro_acc*100:.1f}% | "
                 f"[{r.macro_ci_low*100:.1f}, {r.macro_ci_high*100:.1f}] | "
                 f"{r.accuracy*100:.1f}% | [{r.ci_low*100:.1f}, {r.ci_high*100:.1f}] |")
    L += ["", "## 4. 导师合格线（20261120，按被试级宏平均判定）", ""]
    for name, chk in pass_lines.items():
        if chk.get("status") != "ok":
            L.append(f"- **{name}**：未提供对应数据集/网格，无法判定。")
            continue
        verdict = "达标 ✅" if chk["pass"] else "未达标 ❌"
        if name == "fg_time":
            L.append(f"- **FG time**：被试级宏平均 {chk['subject_macro_accuracy']*100:.1f}%，"
                     f"池化 {chk['pooled_accuracy']*100:.1f}%，下降 {chk['drop_pp']:.1f}pp "
                     f"（上限 {chk['max_drop_pp']:.0f}pp；池化参考 83.7% → 宏平均下限 78.7%）→ **{verdict}**")
        else:
            L.append(f"- **GAIPAT time（{chk['grid']}）**：被试级宏平均 {chk['subject_macro_accuracy']*100:.1f}% "
                     f"（阈值 {chk['threshold']*100:.0f}%）→ **{verdict}**")
    L += ["", "> 判读：若时域 subset（time/σ）在各窗网格（含非重叠对照）下被试级宏平均与 CI 均稳定高于随机且彼此重叠，"
          "则\"时域载体\"结论不依赖窗长与窗重叠；GAIPAT 被试级宏平均应满足导师 ≥85% 及格线。"]
    (out / "eval_metrics_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
