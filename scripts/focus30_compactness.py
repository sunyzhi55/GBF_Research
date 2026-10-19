#!/usr/bin/env python
"""T2 — Feature-compactness analysis (supervisor plan 20260920, step 2).

The missing half of the core claim (discriminability + COMPACTNESS). On the
operator feature table it reports, per difficulty (all/easy/hard) and per
feature subset:

  * within-class scatter (same state across subjects/segments/difficulties)
  * between-class distance (high- vs low-focus centroid separation)
  * Fisher ratio (between^2 / within) and silhouette (state labels)
  * cross-subject compactness: LOSO nearest-centroid assignment accuracy
    (does a NEW subject's windows fall near the correct state cluster?)
  * compactness vs RANDOM labels (window-level permutation): descriptive
  * compactness vs SUBJECT-SWAPPED labels (paired sign-flip at the subject level):
    the inferential p, because the claim is about crossing subjects and windows
    nest inside subjects (pseudo-replication)

Also directly answers T6 (D_alert decomposition) by reporting compactness for
d_alert_abs vs d_alert_norm separately, and — via
``focus_operator.ablation_subsets`` — a 1-D compactness baseline for EVERY
available feature column plus a leave-one-group-out row (``all_minus_<group>``):
which single feature is compact on its own, and what does dropping a whole group
cost?

Input  : --features operator_features_n19.csv (from focus30_operator_build.py)
Outputs: compactness_metrics.csv, compactness_loso_per_subject.csv,
         compactness_summary.json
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

from analysis import focus_compactness as fc  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402

SUBSETS = {
    "time": ["time"],
    "freq_abs": ["freq_abs"],
    "freq_frac": ["freq_frac"],
    "d_alert": ["d_alert"],
    "d_alert_abs": ["d_alert_abs"],
    "d_alert_norm": ["d_alert_norm"],
    "all": ["time", "freq_abs", "freq_frac", "d_alert"],
}

# Subsets whose values are RAW feature-table column names (not FEATURE_GROUPS keys).
RAW_COL_SUBSETS = frozenset({"d_alert_abs", "d_alert_norm"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="T2 feature-compactness analysis")
    p.add_argument("--features", type=str, default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/compactness")
    p.add_argument("--modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    fpath = Path(args.features)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run focus30_operator_build.py first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    print(f"Operator features: {len(feat)} windows | {feat.subject_id.nunique()} subjects | {fpath.name}")

    rows, loso_rows = [], []
    for mode in args.modes:
        sub = feat if mode in ("all", "both") else feat[feat.task_type == mode]
        if sub.empty:
            continue
        subsets = fo.ablation_subsets(sub, fo.resolve_subsets(sub, SUBSETS, RAW_COL_SUBSETS))
        for subset_name, cols in subsets.items():
            d = sub.dropna(subset=cols)
            if len(d) < 10 or d["state"].nunique() < 2:
                continue
            X = standardize(d[cols].to_numpy(float))
            y = (d["state"] == fo.FATIGUE).to_numpy(int)
            s = d["subject_id"].to_numpy()
            summ = fc.compactness_summary(X, y, s, n_perm=args.n_perm, seed=args.seed)
            summ.update({"mode": mode, "subset": subset_name, "n_features": len(cols),
                         "features": ",".join(cols)})
            rows.append(summ)
            for sj, acc in summ.get("loso_per_subject_accuracy", {}).items():
                loso_rows.append({"mode": mode, "subset": subset_name, "subject_id": sj,
                                  "loso_centroid_accuracy": acc})
            print(f"  [{mode:>4s} | {subset_name:>14s}] fisher={summ['fisher_ratio']:.3f} "
                  f"silhouette={summ['silhouette_state']:.3f} "
                  f"LOSO-centroid={summ.get('loso_centroid_accuracy', float('nan'))*100:.1f}% "
                  f"p(window-swap)={summ['fisher_p_vs_random']:.4f} "
                  f"p(subject-swap)={summ.get('fisher_p_subject_swap', float('nan')):.4f}")

    df = pd.DataFrame(rows)
    keep = ["mode", "subset", "n_features", "n_windows", "within_class_scatter",
            "between_class_distance", "fisher_ratio", "silhouette_state",
            "loso_centroid_accuracy", "loso_mean_margin",
            "fisher_p_vs_random", "fisher_p_subject_swap", "features"]
    df[[c for c in keep if c in df.columns]].to_csv(out / "compactness_metrics.csv", index=False, float_format="%.6g")
    if loso_rows:
        pd.DataFrame(loso_rows).to_csv(out / "compactness_loso_per_subject.csv", index=False, float_format="%.6g")

    # headline: full-feature compactness on the main mode + D_alert abs vs norm
    headline = {}
    for subset_name in ("all", "time", "d_alert_abs", "d_alert_norm"):
        r = df[(df["mode"] == "all") & (df["subset"] == subset_name)]
        if len(r):
            r = r.iloc[0]
            headline[subset_name] = {
                "fisher_ratio": float(r["fisher_ratio"]), "silhouette": float(r["silhouette_state"]),
                "loso_centroid_accuracy": float(r.get("loso_centroid_accuracy", np.nan)),
                "fisher_p_vs_random": float(r["fisher_p_vs_random"]),
                "fisher_p_subject_swap": float(r["fisher_p_subject_swap"]),
            }
    summary = {"config": vars(args), "n_subjects": int(feat.subject_id.nunique()),
               "headline_all_mode": headline,
               "single_feature_coverage": fo.all_feature_columns(feat),
               "note": ("紧致性=类内紧+类间分+跨对象落正确簇+优于随机标签。"
                        "推断用 fisher_p_subject_swap（被试级整对标签互换，置换单元=被试）；"
                        "fisher_p_vs_random 为窗口级打乱标签，存在伪重复，仅作描述。"
                        "d_alert_abs vs d_alert_norm 直接回答 T6：若 norm 版紧致性/区分性大幅下降，"
                        "说明 D_alert 主要是整体抖动包装。标准化用全样本统计量（描述性几何度量）。")}
    (out / "compactness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
