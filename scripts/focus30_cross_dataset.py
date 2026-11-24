#!/usr/bin/env python
"""T10 — Cross-dataset validation on GAIPAT (plan 20260920, step 4).

The user's core task 2: apply the SAME operator (configs/focus_operator.yaml,
same features/hyperparameters) to the GAIPAT public dataset and report whether
the cross-subject focus fingerprint still holds. Attitude (advisor): if it does
NOT hold, the operator's value is not negated — the boundary is simply narrower.

GAIPAT: {subject}_{task}_{step}_{event}_{block}_{label}.jsonl, label 1=focused
(-> high focus), 0=distracted (-> low focus), 2/3 discarded; core feature
deviation_cm; short trials (~256 frames). A self-contained loader is used (no
torch / gaipat_dataset import) so the script runs on any analysis machine.

Caveats (written into the boundary doc): short trials -> coarse frequency
resolution; GAIPAT fps may differ (set --fps); construct is distraction (not
fatigue-induced low focus); units are cm. The TIME-DOMAIN operator (σ/IQR/θ,
fps-independent, strongest in the FatigueGuard ablation) is the primary
transfer claim; frequency/D_alert are secondary. The ablation grid mirrors the
FatigueGuard one exactly (focus_operator.ablation_subsets): declared feature
groups, a single-feature run for EVERY available feature column, and
leave-one-group-out rows — which single feature carries the transfer?
Compactness carries both the window-level and the subject-level (label-swap)
permutation p.

Input  : --gaipat-root <GAIPAT_Data>
Outputs: gaipat_operator_features.csv, gaipat_loso.csv, gaipat_per_subject_loso.csv,
         gaipat_compactness.csv, cross_dataset_boundary.md, cross_dataset_summary.json

Statistical unit (supervisor 20261120): subject-level macro mean/median accuracy
+ macro AUC are PRIMARY; pooled window accuracy is secondary. Pass line: GAIPAT
time subject-macro accuracy >= 85%.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_compactness as fc  # noqa: E402
from analysis import focus_eval as fe  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402
from data.io import iter_jsonl  # noqa: E402

GAIPAT_RE = re.compile(
    r"^(?P<subject>\d+)_(?P<task>\w+)_(?P<step>\d+)_(?P<event>\w+)_(?P<block>\d+)_(?P<label>\d+)\.jsonl$", re.I)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T10 GAIPAT cross-dataset operator validation")
    p.add_argument("--gaipat-root", type=str, default="gaipat-root")
    p.add_argument("--config", type=str, default="configs/focus_operator.yaml")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/cross_dataset")
    p.add_argument("--window-size", type=int, default=128, help="GAIPAT trials are short (~256 frames)")
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--fps", type=float, default=30.0, help="GAIPAT sampling rate (verify; affects freq bands only)")
    p.add_argument("--per-sample-norm", action="store_true",
                   help="min-max normalise each trial's deviation_cm (repo convention); default OFF to keep absolute-spread features")
    p.add_argument("--n-perm", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def discover_gaipat(root: Path) -> list[dict]:
    seqs = []
    for p in sorted(root.rglob("*.jsonl")):
        m = GAIPAT_RE.match(p.name)
        if not m:
            continue
        label = int(m.group("label"))
        if label not in (0, 1):
            continue
        seqs.append({"path": p, "subject_id": m.group("subject"), "event": m.group("event").lower(),
                     "state": fo.ALERT if label == 1 else fo.FATIGUE})
    return seqs


def loso_linear_svm(X, y, subjects, seed=42):
    """LOSO linear SVM; primary unit = subject-level macro mean/median + macro AUC."""
    from sklearn.svm import SVC
    subjects = np.asarray(subjects)
    yt, yp, ys, sc, per_subject = [], [], [], [], {}
    for s in sorted(set(subjects.tolist())):
        te = subjects == s; tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0); sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit((X[tr] - mu) / sd, y[tr])
        Xte_z = (X[te] - mu) / sd
        pred = clf.predict(Xte_z)
        yt.extend(y[te].tolist()); yp.extend(pred.tolist()); ys.extend([s] * int(te.sum()))
        sc.extend(clf.decision_function(Xte_z).tolist())
        per_subject[str(s)] = {"accuracy": float((pred == y[te]).mean()), "n_windows": int(te.sum())}
    yt, yp = np.asarray(yt), np.asarray(yp)
    sm = fe.subject_level_metrics(yt, yp, np.asarray(ys), scores=np.asarray(sc))
    for sj, v in sm["per_subject"].items():
        per_subject[sj]["auc"] = v["auc"]
    accs = [v["accuracy"] for v in per_subject.values()]
    return {"accuracy": float((yt == yp).mean()) if yt.size else float("nan"),
            "n_windows": int(yt.size), "n_folds": len(per_subject),
            "fold_acc_mean": float(np.mean(accs)) if accs else float("nan"),
            "fold_acc_median": float(np.median(accs)) if accs else float("nan"),
            "fold_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"),
            "subject_macro_auc": sm["subject_macro_auc"],
            "n_auc_subjects": sm["n_auc_subjects"],
            "pooled_auc": sm["pooled_auc"],
            "per_subject": per_subject}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    root = Path(args.gaipat_root)
    if not root.exists():
        raise SystemExit(f"GAIPAT root does not exist: {root}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = fo.load_operator_config(args.config)
    bands, spec_band = cfg["bands"], tuple(cfg["spectral_vector_band"])

    seqs = discover_gaipat(root)
    if not seqs:
        raise SystemExit(f"no GAIPAT *.jsonl (label 0/1) found under {root}")
    subjects = sorted({s["subject_id"] for s in seqs})
    print(f"GAIPAT: {len(seqs)} trials | {len(subjects)} subjects | window {args.window_size}/{args.stride} "
          f"| fps {args.fps} | per_sample_norm={args.per_sample_norm}")

    all_rows, all_specs = [], []
    for sq in seqs:
        records = list(iter_jsonl(sq["path"]))
        drift = np.array([float(r.get("deviation_cm", 0.0)) for r in records], dtype=np.float64)
        if drift.size < args.window_size:
            continue
        if args.per_sample_norm:
            lo, hi = float(drift.min()), float(drift.max())
            drift = (drift - lo) / (hi - lo + 1e-8)
        meta = {"subject_id": sq["subject_id"], "task_type": sq["event"], "state": sq["state"],
                "seq_name": sq["path"].name}
        rows, specs = fo.drift_window_features(drift, args.window_size, args.stride, args.fps, bands, spec_band, meta)
        all_rows.extend(rows); all_specs.extend(specs)

    if not all_rows:
        raise SystemExit("no GAIPAT windows extracted (trials shorter than window-size?)")
    feat = pd.DataFrame(all_rows)
    feat = fo.add_d_alert(feat, np.stack(all_specs), k=cfg["d_alert"]["k"], seed=args.seed)
    feat.to_csv(out / "gaipat_operator_features.csv", index=False, float_format="%.6g")
    print(f"Operator features: {len(feat)} windows | high {int((feat.state==fo.ALERT).sum())} / "
          f"low {int((feat.state==fo.FATIGUE).sum())} | subjects {feat.subject_id.nunique()}")

    y = (feat["state"] == fo.FATIGUE).to_numpy(int)
    s = feat["subject_id"].to_numpy()
    loso_rows, comp_rows = [], []
    declared = {"time": ["time"], "total_power": ["abs_TOTAL"], "freq_abs": ["freq_abs"],
                "norm_spectral": ["freq_frac"], "d_alert_abs": ["d_alert_abs"],
                "d_alert_norm": ["d_alert_norm"], "d_alert": ["d_alert"],
                "all": ["time", "freq_abs", "freq_frac", "d_alert"]}
    raw_keys = frozenset({"total_power", "d_alert_abs", "d_alert_norm"})
    # same grid as FatigueGuard T3: declared groups + one subset per available
    # feature (which single feature carries the transfer?) + leave-one-group-out
    subsets = fo.ablation_subsets(feat, fo.resolve_subsets(feat, declared, raw_keys))
    for name, cols in subsets.items():
        d = feat.dropna(subset=cols)
        if len(d) < 20 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
            continue
        X = d[cols].to_numpy(float)
        yy = (d["state"] == fo.FATIGUE).to_numpy(int)
        ss = d["subject_id"].to_numpy()
        mu, sd = X.mean(0), X.std(0); sd = np.where(sd < 1e-12, 1.0, sd)
        Xz = (X - mu) / sd
        lo = loso_linear_svm(Xz, yy, ss, args.seed)
        lo.update({"subset": name, "n_features": len(cols),
                   "subj_macro_acc": lo["fold_acc_mean"], "subj_median_acc": lo["fold_acc_median"],
                   "subj_macro_auc": lo["subject_macro_auc"]})
        loso_rows.append(lo)
        cm = fc.compactness_summary(Xz, yy, ss, n_perm=args.n_perm, seed=args.seed)
        cm.update({"subset": name, "n_features": len(cols)})
        comp_rows.append(cm)
        print(f"  [{name:>12s}] subj-macro={lo['fold_acc_mean']*100:.1f}% "
              f"(median {lo['fold_acc_median']*100:.1f}%, AUC {lo['subject_macro_auc']:.3f}) | "
              f"pooled={lo['accuracy']*100:.1f}% ({lo['n_folds']} subj) "
              f"| fisher={cm['fisher_ratio']:.3f} silhouette={cm['silhouette_state']:.3f} "
              f"LOSO-centroid={cm.get('loso_centroid_accuracy', float('nan'))*100:.1f}% vs-random p={cm['fisher_p_vs_random']:.3f}")

    per_subject_rows = [{"subset": r["subset"], "subject_id": sj, **v}
                        for r in loso_rows for sj, v in r["per_subject"].items()]
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_subject"} for r in loso_rows]).to_csv(
        out / "gaipat_loso.csv", index=False, float_format="%.6g")
    if per_subject_rows:
        pd.DataFrame(per_subject_rows).to_csv(out / "gaipat_per_subject_loso.csv", index=False, float_format="%.6g")
    pd.DataFrame([{k: v for k, v in c.items() if k != "loso_per_subject_accuracy"} for c in comp_rows]).to_csv(
        out / "gaipat_compactness.csv", index=False, float_format="%.6g")

    time_row = next((r for r in loso_rows if r["subset"] == "time"), None)
    time_acc = time_row["accuracy"] if time_row else float("nan")
    time_macro = time_row["fold_acc_mean"] if time_row else float("nan")
    pass_line = {"criterion": "GAIPAT time 被试级宏平均 >= 85%（导师合格线 20261120）",
                 "subject_macro_accuracy": time_macro, "threshold": 0.85,
                 "pass": bool(np.isfinite(time_macro) and time_macro >= 0.85)}
    lines = ["# 跨数据集验证边界声明（T10，GAIPAT）", "",
             f"数据：GAIPAT（{len(seqs)} 试次 / {len(subjects)} 被试；focused=高专注, distracted=低专注；deviation_cm）。",
             f"算子：与 FatigueGuard 相同（configs/focus_operator.yaml），窗口 {args.window_size}/{args.stride}，fps={args.fps}，per_sample_norm={args.per_sample_norm}。",
             "统计单元：**被试级宏平均为主**（每被试 LOSO 准确率等权，回答\"新被试的平均表现\"），池化窗级为辅（重叠窗使窗多被试权重偏大）。", "",
             "## 结果", ""]
    for r in loso_rows:
        lines.append(f"- {r['subset']}: 被试级宏平均 {r['fold_acc_mean']*100:.1f}%（中位 {r['fold_acc_median']*100:.1f}%，"
                     f"宏平均 AUC {r['subject_macro_auc']:.3f}，{r['n_auc_subjects']}/{r['n_folds']} 被试可算 AUC）；"
                     f"池化窗级 {r['accuracy']*100:.1f}%（辅；随机 50%）")
    lines.append("- 单特征行覆盖表内全部可用特征（σ/IQR/θ/k、abs_ULF/LF/MF/TOTAL/NOISE、LF_frac/MF_frac、"
                 "d_alert_abs/norm），all_minus_* 为后向删除（去掉整组特征的代价）；与 FatigueGuard 消融 T3 "
                 "同口径对照阅读，属描述性归因，未做多重比较校正。")
    lines += ["", "## 边界与态度", "",
              f"- 时域算子（σ/IQR/θ，与 fps 无关、FatigueGuard 消融中最强）跨数据集被试级宏平均 = {time_macro*100:.1f}%"
              f"（池化窗级 {time_acc*100:.1f}%，辅）。",
              f"- 导师合格线（20261120）：GAIPAT time 被试级宏平均 ≥85% → **{'达标' if pass_line['pass'] else '未达标'}**。",
              "- 约束：GAIPAT 试次短（频域分辨率粗）、fps 可能不同、构念为分心而非疲劳性低专注、单位 cm；频域/D_alert 迁移性需保守解读。",
              "- 导师态度：跨数据集不成立**不否定算子价值**，只收窄边界——即「算子在屏幕动态视觉搜索/疲劳性低专注上成立，在分心构念/短试次上边界更窄」。",
              "- 若时域 LOSO 显著高于随机 → 跨对象可区分性部分泛化；若接近随机 → 明确写为分布外失效，FatigueGuard 同分布结论不受影响。"]
    (out / "cross_dataset_boundary.md").write_text("\n".join(lines), encoding="utf-8")

    summary = {"config": vars(args), "n_trials": len(seqs), "n_subjects": len(subjects),
               "n_windows": int(len(feat)),
               "statistical_unit": "被试级宏平均为主（subj_macro_acc/subj_median_acc/subj_macro_auc），池化窗级为辅（accuracy/pooled_auc）",
               "loso": [{k: v for k, v in r.items() if k != "per_subject"} for r in loso_rows],
               "compactness": [{k: v for k, v in c.items() if k != "loso_per_subject_accuracy"} for c in comp_rows],
               "time_domain_loso_accuracy": time_acc,
               "time_domain_subject_macro_accuracy": time_macro,
               "pass_line": pass_line}
    (out / "cross_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
