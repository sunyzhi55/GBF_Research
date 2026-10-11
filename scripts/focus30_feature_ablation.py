#!/usr/bin/env python
"""T3 — Cross-subject classification feature ablation (plan 20260920, step 2).

Answers: which features ACTUALLY contribute to cross-subject discriminability,
and do the frequency / D_alert features add anything beyond the time-domain
σ/IQR/θ? For each feature subset, run window-level LOSO linear SVM (19 train /
1 test, z-scored with training-fold stats) and report accuracy + per-subject
accuracy + per-subject predictions (the latter feeds the boundary analysis T8).

Subsets (advisor's ablation list):
  time          σ/IQR/θ/k
  total_power   abs_TOTAL only            ("只用总功率")
  freq_abs      all absolute band powers
  norm_spectral LF_frac/MF_frac           ("只用归一化谱形")
  d_alert_abs   absolute D_alert          (T6)
  d_alert_norm  normalised-shape D_alert  (T6)
  d_alert       both D_alert variants
  all           everything combined
Per-feature attribution baselines (single feature alone):
  sigma / iqr / theta / k / LF_frac / MF_frac
  — does "σ/IQR 为主、θ 支持、k 辅助" hold at SINGLE-feature level?

Input  : --features operator_features_n19.csv
Outputs: feature_ablation_loso.csv, per_subject_loso.csv, feature_ablation_summary.json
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

SUBSETS: dict[str, list[str]] = {
    "time": ["time"],
    "total_power": ["abs_TOTAL"],
    "freq_abs": ["freq_abs"],
    "norm_spectral": ["freq_frac"],
    "d_alert_abs": ["d_alert_abs"],
    "d_alert_norm": ["d_alert_norm"],
    "d_alert": ["d_alert"],
    "all": ["time", "freq_abs", "freq_frac", "d_alert"],
    # per-feature attribution baselines (raw column names; single feature alone)
    "sigma": ["sigma"],
    "iqr": ["iqr"],
    "theta": ["theta"],
    "k": ["k"],
    "LF_frac": ["LF_frac"],
    "MF_frac": ["MF_frac"],
}

# Subsets whose values are RAW feature-table column names (not FEATURE_GROUPS keys).
RAW_COL_SUBSETS = {"total_power", "d_alert_abs", "d_alert_norm",
                   "sigma", "iqr", "theta", "k", "LF_frac", "MF_frac"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T3 cross-subject feature ablation (LOSO linear SVM)")
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/ablation")
    p.add_argument("--modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def loso_linear_svm(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, seed: int = 42) -> dict:
    """LOSO linear SVM with per-subject accuracy and predictions."""
    from sklearn.svm import SVC

    subjects = np.asarray(subjects)
    uniq = sorted(set(subjects.tolist()))
    per_subject = {}
    yt_all, yp_all, subj_all = [], [], []
    for s in uniq:
        te = subjects == s
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed)
        clf.fit((Xtr - mu) / sd, y[tr])
        pred = clf.predict((Xte - mu) / sd)
        acc = float((pred == y[te]).mean())
        # per-state correctness (balanced view; classes may be imbalanced per subject)
        hi = y[te] == 0
        lo = y[te] == 1
        per_subject[str(s)] = {
            "accuracy": acc, "n_windows": int(te.sum()),
            "acc_high": float((pred[hi] == 0).mean()) if hi.any() else float("nan"),
            "acc_low": float((pred[lo] == 1).mean()) if lo.any() else float("nan"),
        }
        yt_all.extend(y[te].tolist()); yp_all.extend(pred.tolist()); subj_all.extend([s] * int(te.sum()))
    yt, yp = np.asarray(yt_all), np.asarray(yp_all)
    return {
        "accuracy": float((yt == yp).mean()) if yt.size else float("nan"),
        "n_windows": int(yt.size), "n_folds": len(per_subject),
        "fold_acc_mean": float(np.mean([v["accuracy"] for v in per_subject.values()])) if per_subject else float("nan"),
        "fold_acc_std": float(np.std([v["accuracy"] for v in per_subject.values()], ddof=1)) if len(per_subject) > 1 else float("nan"),
        "per_subject": per_subject,
    }


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    fpath = Path(args.features)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run focus30_operator_build.py first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    print(f"Operator features: {len(feat)} windows | {feat.subject_id.nunique()} subjects")

    ablation_rows, per_subject_rows = [], []
    for mode in args.modes:
        sub = feat if mode in ("all", "both") else feat[feat.task_type == mode]
        if sub.empty:
            continue
        for name, groups in SUBSETS.items():
            # raw-column subsets (singles / d_alert / total_power) vs FEATURE_GROUPS keys
            if name in RAW_COL_SUBSETS:
                cols = [c for c in groups if c in sub.columns]
            else:
                cols = fo.feature_columns(sub, groups)
            cols = [c for c in cols if c in sub.columns]
            if not cols:
                continue
            d = sub.dropna(subset=cols)
            if len(d) < 20 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
                continue
            X = d[cols].to_numpy(float)
            y = (d["state"] == fo.FATIGUE).to_numpy(int)
            s = d["subject_id"].to_numpy()
            res = loso_linear_svm(X, y, s, seed=args.seed)
            ablation_rows.append({"mode": mode, "subset": name, "n_features": len(cols),
                                  "features": ",".join(cols), "accuracy": res["accuracy"],
                                  "fold_acc_mean": res["fold_acc_mean"], "fold_acc_std": res["fold_acc_std"],
                                  "n_windows": res["n_windows"], "n_folds": res["n_folds"]})
            for sj, v in res["per_subject"].items():
                per_subject_rows.append({"mode": mode, "subset": name, "subject_id": sj, **v})
            print(f"  [{mode:>4s} | {name:>13s}] LOSO acc={res['accuracy']*100:.1f}% "
                  f"(±{res['fold_acc_std']*100:.1f}%, {res['n_folds']} folds, {len(cols)} feat)")

    ab = pd.DataFrame(ablation_rows)
    ab.to_csv(out / "feature_ablation_loso.csv", index=False, float_format="%.6g")
    if per_subject_rows:
        pd.DataFrame(per_subject_rows).to_csv(out / "per_subject_loso.csv", index=False, float_format="%.6g")

    # increment of frequency/D_alert over time-only (main mode)
    inc = {}
    main_mode = "all" if "all" in args.modes else args.modes[0]
    base = ab[(ab["mode"] == main_mode) & (ab["subset"] == "time")]["accuracy"]
    base_acc = float(base.iloc[0]) if len(base) else float("nan")
    for name in ("total_power", "norm_spectral", "d_alert_abs", "d_alert_norm", "all"):
        a = ab[(ab["mode"] == main_mode) & (ab["subset"] == name)]["accuracy"]
        if len(a) and np.isfinite(base_acc):
            inc[name] = {"accuracy": float(a.iloc[0]), "increment_over_time": float(a.iloc[0]) - base_acc}
    # single-feature attribution accuracies (main mode) — descriptive, no correction
    per_feature = {}
    for name in ("sigma", "iqr", "theta", "k", "LF_frac", "MF_frac"):
        a = ab[(ab["mode"] == main_mode) & (ab["subset"] == name)]["accuracy"]
        if len(a):
            per_feature[name] = float(a.iloc[0])
    summary = {"config": vars(args), "base_time_only_accuracy": base_acc,
               "increments": inc,
               "per_feature_accuracy": per_feature or None,
               "note": ("特征消融：若仅 time(σ/IQR/θ) 即接近全特征准确率，则频域/D_alert 独立增量有限。"
                        "d_alert_abs vs d_alert_norm 增量对比回答 T6（绝对版强、归一化谱形版弱=整体抖动包装）。"
                        "per_feature_accuracy 为单特征归因基线（描述性，未做多重比较校正；"
                        "组级结论仍以 time/all 为准）。per_subject_loso.csv 供 T8 边界发现（错分被试）。")}
    (out / "feature_ablation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\n[increment over time-only @ {main_mode}] " +
          ", ".join(f"{k}:{v['increment_over_time']:+.3f}" for k, v in inc.items()))
    print(f"Outputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
