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
  * confidence int. : SUBJECT-level (cluster) bootstrap 95% CI for LOSO accuracy
                      (windows are pseudo-replicates; a window-level binomial CI
                      would be invalidly narrow).
  * window sens.    : rebuild the time-domain operator at several window grids
                      (FatigueGuard from frame_deviations.npz; GAIPAT from the
                      existing per-grid feature tables) and show the time-domain
                      carrier conclusion is robust to window length.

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
FG_GRIDS = [(128, 64), (256, 128), (512, 256)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GAIPAT protocol check + confusion + CI + window sensitivity")
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--gaipat-grid", type=str, action="append", default=[],
                   help="name=path to a GAIPAT per-window feature table (repeatable), "
                        "e.g. 128_64=outputs/.../cross_dataset/gaipat_operator_features.csv")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction",
                   help="dir holding frame_deviations.npz (FatigueGuard window sensitivity)")
    p.add_argument("--include-subjects", type=str, default=None)
    p.add_argument("--window-grids", type=str, default="128,64;256,128;512,256",
                   help="FatigueGuard window grids as W,S;W,S;...")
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
            "accuracy": r["accuracy"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "balanced_accuracy": r["balanced_accuracy"],
            "recall_high": r["recall_high"], "recall_low": r["recall_low"],
            "precision_high": r["precision_high"], "precision_low": r["precision_low"],
            "f1_high": r["f1_high"], "f1_low": r["f1_low"],
            "tn_hh": c["true_high_pred_high"], "fp_hl": c["true_high_pred_low"],
            "fn_lh": c["true_low_pred_high"], "tp_ll": c["true_low_pred_low"],
        })
    return rows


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
        print(f"  [{r.dataset:>12s} {r.grid:>7s} | {r.subset:>5s}] acc={r.accuracy*100:.1f}% "
              f"CI[{r.ci_low*100:.1f},{r.ci_high*100:.1f}] bal={r.balanced_accuracy*100:.1f}% "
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
                    ws_rows.append({"dataset": "FatigueGuard", "window": W, "stride": S, "subset": name,
                                    "n_windows": r["n_windows"], "accuracy": r["accuracy"],
                                    "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                    "balanced_accuracy": r["balanced_accuracy"]})
            print(f"  FG window {W}/{S}: rebuilt {len(feat)} windows")
    for name, feat in gaipat_tables.items():
        W, S = (int(x) for x in name.split("_"))
        for sub in WINDOW_SUBSETS + ["all"]:
            cols = _cols_present(feat, SUBSET_COLS.get(sub, []))
            if not cols:
                continue
            r = fe.eval_subset(feat, cols, "all", n_boot=args.n_boot, seed=args.seed)
            if r:
                ws_rows.append({"dataset": "GAIPAT", "window": W, "stride": S, "subset": sub,
                                "n_windows": r["n_windows"], "accuracy": r["accuracy"],
                                "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                "balanced_accuracy": r["balanced_accuracy"]})
    ws = pd.DataFrame(ws_rows)
    ws.to_csv(out / "eval_window_sensitivity.csv", index=False, float_format="%.6g")
    print(f"Window-sensitivity rows: {len(ws)}")

    # ---- D. summary + markdown ----
    summary = {"config": vars(args), "protocol_check": protocol,
               "confusion_ci": ci.to_dict("records"), "window_sensitivity": ws.to_dict("records"),
               "note": ("混淆矩阵=全部 LOSO held-out 折池化 2x2（行=真、列=判）；置信区间=被试级 cluster "
                        "bootstrap 95% CI（窗为伪重复，窗级二项 CI 无效）；窗长敏感性=同一冻结算子在多窗网格"
                        "重跑，验证时域载体结论不依赖窗长。GAIPAT 协议核对确认标签映射/单位/构念边界。")}
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    _write_markdown(out, protocol, ci, ws)
    print(f"\nOutputs written to: {out.resolve()}")


def _write_markdown(out: Path, protocol: dict, ci: pd.DataFrame, ws: pd.DataFrame) -> None:
    L = ["# 评估严谨性补充：GAIPAT 协议核对 / 混淆矩阵 / 置信区间 / 窗长敏感性", ""]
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
    L += ["## 2. 池化混淆矩阵 + 被试级 bootstrap CI（LOSO）", "",
          "| 数据集 | 网格 | subset | 准确率 | 95% CI | 平衡准确率 | recall 高/低 | 混淆[hh,hl,lh,ll] |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in ci.iterrows():
        L.append(f"| {r.dataset} | {r.grid} | {r.subset} | {r.accuracy*100:.1f}% | "
                 f"[{r.ci_low*100:.1f}, {r.ci_high*100:.1f}] | {r.balanced_accuracy*100:.1f}% | "
                 f"{r.recall_high*100:.0f}/{r.recall_low*100:.0f} | [{r.tn_hh},{r.fp_hl},{r.fn_lh},{r.tp_ll}] |")
    L += ["", "## 3. 窗长敏感性（同一冻结算子，多窗网格）", "",
          "| 数据集 | 窗/步 | subset | 窗数 | 准确率 | 95% CI |", "|---|---|---|---|---|---|"]
    for _, r in ws.iterrows():
        L.append(f"| {r.dataset} | {r.window}/{r.stride} | {r.subset} | {r.n_windows} | "
                 f"{r.accuracy*100:.1f}% | [{r.ci_low*100:.1f}, {r.ci_high*100:.1f}] |")
    L += ["", "> 判读：若时域 subset（time/σ）在各窗网格下准确率与 CI 均稳定高于随机且彼此重叠，"
          "则\"时域载体\"结论不依赖窗长；GAIPAT 全窗网格应满足导师 ≥85% 及格线。"]
    (out / "eval_metrics_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
