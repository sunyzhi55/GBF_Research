#!/usr/bin/env python
"""Joint-separability (confidence-ellipse) experiment for the GBF operator.

Rebuilt as a clean GBF experiment (the old Gamma θ/k version lives, unchanged, in
``supplementary/verify_h1_h2_core.py`` -> ``figures.py::fig3``). Two panels:

  (a) **GBF channel** — 95% confidence ellipses of the high- vs low-focus window
      clouds in a 2-D plane spanned by TWO operator features chosen IN CODE below
      (``GBF_FEATURES``). Default ``[sigma, iqr]``: both are empirical distribution
      statistics computed directly from the window samples, so they are
      methodologically commensurate. (``theta``/``k`` are Gamma-MLE parameters — a
      different estimator family — and should NOT be mixed with sigma/iqr in one
      joint ellipse; see README_GBF.md §4.)
  (b) **Facial negative control** — the same ellipses on the non-gaze channel
      (facial_landmark_35 -> pooled PCA pc1/pc2). Expected to barely separate.

Quantifies, per channel: centroid distance ``D_between``, separation ratio ``SR``,
95% ellipse overlap fraction, and a state-label permutation p. Channel specificity
= GBF separates (high SR, low overlap, small p) while the facial control does not.

Input  : --features  operator_features_n19.csv  (focus30_operator_build.py)
         --data-root FatigueGuard JSONL         (for the facial control panel)
Outputs: separability_metrics.csv, separability_summary.json,
         separability_ellipses.{png,pdf}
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
from analysis import focus_raw as fr  # noqa: E402
from analysis import focus_separability as fsep  # noqa: E402

# ══════════════════════════════════════════════════════════════════════
# 在此处直接指定用于"联合分离性"椭圆的两个 GBF 特征（不走命令行）。
# 全部可选特征（operator_features 表的列）：
#   ALL_FEATURES = sigma, iqr, theta, k,
#                  abs_ULF, abs_LF, abs_MF, abs_TOTAL, abs_NOISE,
#                  LF_frac, MF_frac, d_alert_abs, d_alert_norm
# 方法学约束：sigma/iqr 是"经验分布统计量"，theta/k 是"Gamma-MLE 拟合参数"，
#   二者估计方法不同源，不宜放进同一个联合椭圆。默认用同族的 [sigma, iqr]。
#   如需换轴，只改下面这一行即可（例如 ["theta", "k"] 或 ["d_alert_abs", "sigma"]）。
# ══════════════════════════════════════════════════════════════════════
GBF_FEATURES = ["sigma", "iqr"]
ALL_FEATURES = ["sigma", "iqr", "theta", "k", "abs_ULF", "abs_LF", "abs_MF",
                "abs_TOTAL", "abs_NOISE", "LF_frac", "MF_frac", "d_alert_abs", "d_alert_norm"]
MODE = "all"  # "all" / "easy" / "hard"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GBF joint-separability (confidence-ellipse) experiment")
    p.add_argument("--features", type=str,
                   default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--data-root", type=str, default=None,
                   help="FatigueGuard JSONL root (for the facial negative-control panel)")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/separability")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--local-mean-size", type=int, default=16)
    p.add_argument("--landmark-dim", type=int, default=70)
    p.add_argument("--per-sample-norm", action="store_true")
    p.add_argument("--level", type=float, default=0.95, help="confidence-ellipse level")
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def _draw_ellipse(ax, ell, color, label):
    from matplotlib import patches
    if not ell:
        return
    e = patches.Ellipse(xy=(ell["mu"][0], ell["mu"][1]), width=ell["width"],
                        height=ell["height"], angle=ell["angle"],
                        facecolor=color, edgecolor=color, alpha=0.18, linewidth=1.2, label=label)
    ax.add_patch(e)
    ax.plot(ell["mu"][0], ell["mu"][1], marker="o", color=color, markersize=4, zorder=5)


def plot_panels(panels, out, level):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from analysis.nature_style import ALERT_COLOR, FATIGUE_COLOR, set_nature_rc
        set_nature_rc()
    except Exception:
        ALERT_COLOR, FATIGUE_COLOR = "#4C72B0", "#C44E52"
    panels = [p for p in panels if p is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.0), squeeze=False)
    for ax, pn in zip(axes[0], panels):
        hi, lo, sep = pn["high"], pn["low"], pn["sep"]
        ax.scatter(hi[:, 0], hi[:, 1], s=6, color=ALERT_COLOR, alpha=0.35, edgecolors="none", label="High focus")
        ax.scatter(lo[:, 0], lo[:, 1], s=6, color=FATIGUE_COLOR, alpha=0.35, edgecolors="none", label="Low focus")
        _draw_ellipse(ax, sep.get("ell_high"), ALERT_COLOR, f"{level*100:.0f}% high")
        _draw_ellipse(ax, sep.get("ell_low"), FATIGUE_COLOR, f"{level*100:.0f}% low")
        ax.set_xlabel(pn["xlabel"]); ax.set_ylabel(pn["ylabel"])
        ax.set_title(pn["title"])
        ax.legend(loc="best", fontsize=6)
        ax.text(0.02, 0.98,
                f"SR={sep.get('SR', float('nan')):.2f}\noverlap={sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}%\n"
                f"perm p={sep.get('SR_perm_p', float('nan')):.3g}\nn=({sep.get('n_high')}/{sep.get('n_low')})",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.8", alpha=0.9))
        ax.relim(); ax.autoscale_view()
    fig.tight_layout()
    fig.savefig(out / "separability_ellipses.png", dpi=200)
    fig.savefig(out / "separability_ellipses.pdf")
    plt.close(fig)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    fpath = Path(args.features)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run focus30_operator_build.py first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    sub = feat if MODE in ("all", "both") else feat[feat.task_type == MODE]
    print(f"Operator features: {len(sub)} windows (mode={MODE}) | GBF_FEATURES={GBF_FEATURES}")

    gbf_cols = [c for c in GBF_FEATURES if c in sub.columns]
    if len(gbf_cols) != 2:
        raise SystemExit(f"GBF_FEATURES must name exactly 2 existing columns; got {gbf_cols}. "
                         f"Available: {ALL_FEATURES}")
    d = sub.dropna(subset=gbf_cols)
    Xg = d[gbf_cols].to_numpy(float)
    is_hi = (d["state"] == fo.ALERT).to_numpy()
    gbf_hi, gbf_lo = Xg[is_hi], Xg[~is_hi]
    gbf_sep = fsep.separation_summary(gbf_hi, gbf_lo, level=args.level, n_perm=args.n_perm, seed=args.seed)
    print(f"  [GBF {'/'.join(gbf_cols)}] SR={gbf_sep.get('SR', float('nan')):.3f} "
          f"D_between={gbf_sep.get('D_between', float('nan')):.2f} "
          f"overlap={gbf_sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}% "
          f"perm p={gbf_sep.get('SR_perm_p', float('nan')):.4g}")

    panels = [{"high": gbf_hi, "low": gbf_lo, "sep": gbf_sep,
               "xlabel": gbf_cols[0], "ylabel": gbf_cols[1],
               "title": f"(a) GBF channel — {gbf_cols[0]} vs {gbf_cols[1]}"}]
    metric_rows = [{"channel": "GBF", "features": "/".join(gbf_cols), "mode": MODE,
                    **{k: v for k, v in gbf_sep.items() if not k.startswith("ell")}}]

    # ---- facial negative control ----
    face_sep = None
    if args.data_root:
        root = Path(args.data_root)
        if root.exists():
            meta, _dev, face = fr.fg_raw_window_table(
                root, args.window_size, args.stride, args.local_mean_size,
                args.per_sample_norm, args.landmark_dim)
            if face is not None:
                fmeta = fr.facial_pca_windows(face, meta, n_components=2, seed=args.seed)
                fsub = fmeta if MODE in ("all", "both") else fmeta[fmeta.task_type == MODE]
                fsub = fsub.dropna(subset=["pc1", "pc2"])
                fh = fsub[fsub.state == fo.ALERT][["pc1", "pc2"]].to_numpy(float)
                fl = fsub[fsub.state == fo.FATIGUE][["pc1", "pc2"]].to_numpy(float)
                if len(fh) >= 3 and len(fl) >= 3:
                    face_sep = fsep.separation_summary(fh, fl, level=args.level, n_perm=args.n_perm, seed=args.seed)
                    print(f"  [Facial control pc1/pc2] SR={face_sep.get('SR', float('nan')):.3f} "
                          f"overlap={face_sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}% "
                          f"perm p={face_sep.get('SR_perm_p', float('nan')):.4g}")
                    panels.append({"high": fh, "low": fl, "sep": face_sep,
                                   "xlabel": "Facial PC1", "ylabel": "Facial PC2",
                                   "title": "(b) Facial appearance (negative control)"})
                    metric_rows.append({"channel": "facial_control", "features": "pc1/pc2", "mode": MODE,
                                        **{k: v for k, v in face_sep.items() if not k.startswith("ell")}})
            else:
                print("  [warn] facial_landmark_35 absent — negative-control panel skipped")
        else:
            print(f"  [warn] data-root {root} not found — negative-control panel skipped")
    else:
        print("  [info] no --data-root: GBF panel only (pass --data-root for the facial control)")

    pd.DataFrame(metric_rows).to_csv(out / "separability_metrics.csv", index=False, float_format="%.6g")

    specificity = None
    if face_sep is not None:
        specificity = {
            "SR_gbf_minus_facial": float(gbf_sep.get("SR", np.nan) - face_sep.get("SR", np.nan)),
            "overlap_gbf_lt_facial": bool(gbf_sep.get("ellipse_overlap_frac_of_min", 1.0)
                                          < face_sep.get("ellipse_overlap_frac_of_min", 0.0)),
        }
    summary = {
        "config": {k: v for k, v in vars(args).items()},
        "gbf_features": gbf_cols, "all_features": ALL_FEATURES, "mode": MODE,
        "gbf": {k: v for k, v in gbf_sep.items() if not k.startswith("ell")},
        "facial_control": ({k: v for k, v in face_sep.items() if not k.startswith("ell")}
                           if face_sep is not None else None),
        "channel_specificity": specificity,
        "note": ("联合分离性：GBF 通道（默认 [sigma,iqr] 同族经验统计量）高/低专注 95% 置信椭圆应彼此分离"
                 "（SR 大、overlap 小、perm p 小）；面部阴性对照应几乎重叠（SR≈0）。"
                 "特征轴由代码顶部 GBF_FEATURES 全局变量指定，不走命令行；sigma/iqr 与 theta/k 不同源，勿混轴。"),
    }
    (out / "separability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    if not args.no_plot:
        try:
            plot_panels(panels, out, args.level)
        except Exception as e:
            print(f"  [skip] plot: {e}")

    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
