#!/usr/bin/env python
"""Joint-separability (confidence-ellipse) experiment for the GBF operator.

Rebuilt as a clean GBF experiment (the old Gamma θ/k version lives, unchanged, in
``supplementary/verify_h1_h2_core.py`` -> ``figures.py::fig3``). Two panels per
task mode:

  (a) **GBF channel** — 95% confidence ellipses of the high- vs low-focus clouds
      in a 2-D plane spanned by TWO operator features chosen IN CODE below
      (``GBF_FEATURES``). Default ``[sigma, iqr]``: both are empirical
      distribution statistics computed directly from the window samples, so they
      are methodologically commensurate. (``theta``/``k`` are Gamma-MLE
      parameters — a different estimator family — and should NOT be mixed with
      sigma/iqr in one joint ellipse; see README_GBF.md §4.)
  (b) **Facial negative control** — the same ellipses on the non-gaze channel
      (facial_landmark_35 -> pooled PCA pc1/pc2). Expected to barely separate.

Analysis unit (20261012 revision): the PRIMARY ellipse / SR / permutation are
computed on **per-subject state means** — one point per subject-state, equal
weight per subject — which matches the quantifier of the cross-subject
fingerprint claim ("same-state SUBJECTS cluster apart from the other state")
and keeps the state-label permutation strict (n ≈ 19 per state, no
autocorrelated overlapping windows). The per-window results are kept ONLY as
appendix metric rows (``unit="window"`` in ``separability_metrics.csv`` /
``separability_summary.json``); the figure itself draws subject means only,
styled after the archived ``figures.fig3_confidence_ellipses`` (white-edged
dots, unlabelled ellipses, annotation top-left, legend bottom-right). SR /
overlap values from the two units are NOT comparable (aggregation shrinks the
within-state radius).

Quantifies, per channel and unit: centroid distance ``D_between``,
separation ratio ``SR``, 95% ellipse overlap fraction, and a state-label
permutation p. Channel specificity = GBF separates (high SR, low overlap,
small p) while the facial control does not.

Input  : --features  operator_features_n19.csv  (focus30_operator_build.py)
         --data-root FatigueGuard JSONL         (for the facial control panel)
         --include-subjects included_subjects.csv (n=19 gate for that panel)
Outputs: separability_metrics.csv (unit column: subject / window),
         separability_summary.json,
         separability_ellipses_{mode}.{png,pdf}  (one figure per task mode)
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
from data.io import load_included_subjects  # noqa: E402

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
DEFAULT_MODES = ["all", "easy", "hard"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GBF joint-separability (confidence-ellipse) experiment")
    p.add_argument("--features", type=str,
                   default="outputs/focus30_n19/operator/operator_features_n19.csv")
    p.add_argument("--data-root", type=str, default=None,
                   help="FatigueGuard JSONL root (for the facial negative-control panel)")
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 gate). The control panel reads raw JSONL, so without "
                        "this it sits on 20 subjects next to the 19-subject GBF panel.")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/separability")
    p.add_argument("--modes", type=str, nargs="*", default=list(DEFAULT_MODES),
                   help="task modes to analyse; one figure per mode")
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


def _draw_ellipse(ax, ell, color):
    """95% data ellipse, mirroring ``figures._draw_ellipse`` (no legend entry)."""
    from matplotlib import patches
    if not ell:
        return
    e = patches.Ellipse(xy=(ell["mu"][0], ell["mu"][1]), width=ell["width"],
                        height=ell["height"], angle=ell["angle"],
                        facecolor=color, edgecolor=color, alpha=0.18, linewidth=1.1)
    ax.add_patch(e)
    ax.plot(ell["mu"][0], ell["mu"][1], marker="o", color=color, markersize=4, zorder=5)


def subject_mean_xy(df: pd.DataFrame, cols: list[str], mode: str):
    """Per-subject state-mean points (equal weight per subject).

    Filters to ``mode``, drops NaN windows, averages the features over all
    windows of each (subject, state), and keeps only subjects present in BOTH
    states. Returns (points_high, points_low, n_high, n_low).
    """
    sub = df if mode in ("all", "both") else df[df["task_type"] == mode]
    sub = sub.dropna(subset=cols)
    if sub.empty:
        return None, None, 0, 0
    g = sub.groupby(["subject_id", "state"], as_index=False)[cols].mean()
    hi = g[g["state"] == fo.ALERT]
    lo = g[g["state"] == fo.FATIGUE]
    common = sorted(set(hi["subject_id"]) & set(lo["subject_id"]))
    hi = hi[hi["subject_id"].isin(common)].sort_values("subject_id")
    lo = lo[lo["subject_id"].isin(common)].sort_values("subject_id")
    if not common:
        return None, None, 0, 0
    return (hi[cols].to_numpy(float), lo[cols].to_numpy(float), len(hi), len(lo))


_ELL_KEYS = ("ell_high", "ell_low")  # matplotlib ellipse params, excluded from CSV/JSON


def _metric_row(channel: str, features: str, mode: str, unit: str, sep: dict) -> dict:
    return {"channel": channel, "features": features, "mode": mode, "unit": unit,
            **{k: v for k, v in sep.items() if k not in _ELL_KEYS}}


def _strip_ell(sep: dict) -> dict:
    """JSON-safe view of a separation dict (drop matplotlib ellipse params)."""
    return {k: v for k, v in sep.items() if k not in _ELL_KEYS}


def _safe_summary(hi, lo, level: float, n_perm: int, seed: int) -> dict:
    """separation_summary with NaN placeholders when a unit has too few points."""
    hi = np.asarray(hi, dtype=float) if hi is not None else np.zeros((0, 2))
    lo = np.asarray(lo, dtype=float) if lo is not None else np.zeros((0, 2))
    ok = (hi.ndim == 2 and lo.ndim == 2 and hi.shape[1] == 2 and lo.shape[1] == 2
          and hi.shape[0] >= 3 and lo.shape[0] >= 3)
    if not ok:
        return {"n_high": int(hi.shape[0]) if hi.ndim == 2 else 0,
                "n_low": int(lo.shape[0]) if lo.ndim == 2 else 0,
                "D_between": float("nan"), "R_high": float("nan"), "R_low": float("nan"),
                "SR": float("nan"), "SR_perm_p": float("nan"),
                "ellipse_overlap_frac_of_min": float("nan"),
                "ellipse_overlap_jaccard": float("nan"), "ellipse_overlapping": None,
                "ell_high": None, "ell_low": None}
    return fsep.separation_summary(hi, lo, level=level, n_perm=n_perm, seed=seed)


def _plot_panel(ax, pn, level):
    """Panel style mirrors ``figures.fig3_confidence_ellipses``: subject-mean
    scatter (white-edged dots), unlabelled ellipses, annotation box top-left,
    legend (High/Low focus only) bottom-right."""
    hi_s, lo_s = pn["high_subjects"], pn["low_subjects"]
    sep = pn["sep"]
    for pts, color, lab in ((hi_s, pn["c_high"], "High focus"),
                            (lo_s, pn["c_low"], "Low focus")):
        if pts is not None and len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=15, color=color,
                       edgecolors="white", linewidths=0.3, zorder=4, label=lab)
    _draw_ellipse(ax, sep.get("ell_high"), pn["c_high"])
    _draw_ellipse(ax, sep.get("ell_low"), pn["c_low"])
    ax.set_xlabel(pn["xlabel"]); ax.set_ylabel(pn["ylabel"])
    ax.set_title(pn["title"])
    ax.legend(loc="lower right")
    ax.text(0.02, 0.98,
            f"SR = {sep.get('SR', float('nan')):.2f} (subject-level)\n"
            f"overlap = {sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}%\n"
            f"perm p = {sep.get('SR_perm_p', float('nan')):.3g}\n"
            f"n = ({sep.get('n_high')}/{sep.get('n_low')}) subjects",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.92))
    ax.relim(); ax.autoscale_view()


def plot_panels(panels, out: Path, level: float, mode: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from analysis.nature_style import (ALERT_COLOR, DOUBLE_COL, FATIGUE_COLOR,
                                           add_panel_label, save_fig, set_nature_rc)
        set_nature_rc()
    except Exception:  # fallback if nature_style is unavailable
        ALERT_COLOR, FATIGUE_COLOR = "#2E86AB", "#A23B72"
        DOUBLE_COL, add_panel_label, save_fig = 180 / 25.4, None, None
    panels = [p for p in panels if p is not None]
    fig, axes = plt.subplots(1, len(panels), figsize=(DOUBLE_COL, DOUBLE_COL * 0.52), squeeze=False)
    for i, (ax, pn) in enumerate(zip(axes[0], panels)):
        _plot_panel(ax, pn, level)
        if add_panel_label is not None:
            add_panel_label(ax, "ab"[i])
    fig.tight_layout()
    if save_fig is not None:
        save_fig(fig, out / f"separability_ellipses_{mode}")
    else:
        fig.savefig(out / f"separability_ellipses_{mode}.png", dpi=200)
        fig.savefig(out / f"separability_ellipses_{mode}.pdf")
        plt.close(fig)


def channel_panels_for_mode(feat: pd.DataFrame, fmeta: pd.DataFrame | None,
                            gbf_cols: list[str], mode: str,
                            level: float, n_perm: int, seed: int):
    """Compute subject-level + window-level separations for one mode.

    Returns (panels, metric_rows, mode_summary_dict).
    """
    ALERT_C, FATIGUE_C = "#4C72B0", "#C44E52"
    panels, metric_rows = [], []
    mode_summary: dict = {}

    # ---- GBF channel ----
    sub = feat if mode in ("all", "both") else feat[feat["task_type"] == mode]
    d = sub.dropna(subset=gbf_cols)
    if d.empty or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
        print(f"  [skip] mode {mode}: insufficient GBF windows/subjects")
        return [], [], {}
    Xw = d[gbf_cols].to_numpy(float)
    is_hi = (d["state"] == fo.ALERT).to_numpy()
    hi_s, lo_s, n_hi_s, n_lo_s = subject_mean_xy(feat, gbf_cols, mode)
    win_sep = _safe_summary(Xw[is_hi], Xw[~is_hi], level, n_perm, seed)
    subj_sep = _safe_summary(hi_s, lo_s, level, n_perm, seed)
    metric_rows.append(_metric_row("GBF", "/".join(gbf_cols), mode, "subject", subj_sep))
    metric_rows.append(_metric_row("GBF", "/".join(gbf_cols), mode, "window", win_sep))
    panels.append({
        "high_subjects": hi_s, "low_subjects": lo_s, "sep": subj_sep,
        "c_high": ALERT_C, "c_low": FATIGUE_C,
        "xlabel": gbf_cols[0], "ylabel": gbf_cols[1],
        "title": f"GBF channel ({gbf_cols[0]} vs {gbf_cols[1]}) — {mode}",
    })
    print(f"  [GBF {'/'.join(gbf_cols)} | {mode} | subject] "
          f"SR={subj_sep.get('SR', float('nan')):.3f} "
          f"D_between={subj_sep.get('D_between', float('nan')):.2f} "
          f"overlap={subj_sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}% "
          f"perm p={subj_sep.get('SR_perm_p', float('nan')):.4g} "
          f"n=({subj_sep.get('n_high')}/{subj_sep.get('n_low')}) subjects")
    print(f"  [GBF {'/'.join(gbf_cols)} | {mode} | window] "
          f"SR={win_sep.get('SR', float('nan')):.3f} "
          f"overlap={win_sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}% "
          f"perm p={win_sep.get('SR_perm_p', float('nan')):.4g} "
          f"n=({win_sep.get('n_high')}/{win_sep.get('n_low')}) windows")
    mode_summary["gbf"] = {"subject": _strip_ell(subj_sep), "window": _strip_ell(win_sep)}

    # ---- facial negative control ----
    if fmeta is not None and not fmeta.empty and {"pc1", "pc2"} <= set(fmeta.columns):
        fh_s, fl_s, fnh, fnl = subject_mean_xy(fmeta, ["pc1", "pc2"], mode)
        fsub = fmeta if mode in ("all", "both") else fmeta[fmeta["task_type"] == mode]
        fsub = fsub.dropna(subset=["pc1", "pc2"])
        fh_w = fsub[fsub.state == fo.ALERT][["pc1", "pc2"]].to_numpy(float)
        fl_w = fsub[fsub.state == fo.FATIGUE][["pc1", "pc2"]].to_numpy(float)
        if (fh_s is not None and len(fh_s) >= 3 and len(fl_s) >= 3) or (len(fh_w) >= 3 and len(fl_w) >= 3):
            f_win_sep = _safe_summary(fh_w, fl_w, level, n_perm, seed)
            f_subj_sep = _safe_summary(fh_s, fl_s, level, n_perm, seed)
            metric_rows.append(_metric_row("facial_control", "pc1/pc2", mode, "subject", f_subj_sep))
            metric_rows.append(_metric_row("facial_control", "pc1/pc2", mode, "window", f_win_sep))
            panels.append({
                "high_subjects": fh_s, "low_subjects": fl_s, "sep": f_subj_sep,
                "c_high": ALERT_C, "c_low": FATIGUE_C,
                "xlabel": "Facial PC1", "ylabel": "Facial PC2",
                "title": f"Facial appearance (negative control) — {mode}",
            })
            print(f"  [Facial pc1/pc2 | {mode} | subject] "
                  f"SR={f_subj_sep.get('SR', float('nan')):.3f} "
                  f"overlap={f_subj_sep.get('ellipse_overlap_frac_of_min', float('nan'))*100:.1f}% "
                  f"perm p={f_subj_sep.get('SR_perm_p', float('nan')):.4g} "
                  f"n=({f_subj_sep.get('n_high')}/{f_subj_sep.get('n_low')}) subjects")
            mode_summary["facial_control"] = {"subject": _strip_ell(f_subj_sep), "window": _strip_ell(f_win_sep)}
        else:
            print(f"  [Facial pc1/pc2 | {mode}] too few subjects/windows — skipped")
    return panels, metric_rows, mode_summary


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    fpath = Path(args.features)
    if not fpath.exists():
        raise SystemExit(f"missing {fpath}; run focus30_operator_build.py first")
    feat = pd.read_csv(fpath, dtype={"subject_id": str})
    print(f"Operator features: {len(feat)} windows | {feat.subject_id.nunique()} subjects "
          f"| GBF_FEATURES={GBF_FEATURES} | modes={args.modes}")

    gbf_cols = [c for c in GBF_FEATURES if c in feat.columns]
    if len(gbf_cols) != 2:
        raise SystemExit(f"GBF_FEATURES must name exactly 2 existing columns; got {gbf_cols}. "
                         f"Available: {ALL_FEATURES}")

    # ---- facial per-window PCA table (shared across modes) ----
    fmeta = None
    if args.data_root:
        root = Path(args.data_root)
        if root.exists():
            meta, _dev, face = fr.fg_raw_window_table(
                root, args.window_size, args.stride, args.local_mean_size,
                args.per_sample_norm, args.landmark_dim)
            ids = load_included_subjects(args.include_subjects)
            if args.include_subjects and ids is None:
                print(f"[warn] --include-subjects {args.include_subjects} unusable — control panel on full sample")
            if ids is not None:
                mask = meta["subject_id"].astype(str).str.zfill(2).isin(ids).to_numpy()
                print(f"  n=19 gate (control panel reads raw JSONL): {meta['subject_id'].nunique()} -> "
                      f"{meta.loc[mask, 'subject_id'].nunique()} subjects, {int(mask.sum())} windows")
                meta = meta[mask].reset_index(drop=True)
                if face is not None:
                    face = face[mask]
            if face is not None:
                fmeta = fr.facial_pca_windows(face, meta, n_components=2, seed=args.seed)
                print(f"Facial control: {len(fmeta)} windows -> pooled PCA pc1/pc2")
            else:
                print("  [warn] facial_landmark_35 absent — negative-control panel skipped")
        else:
            print(f"  [warn] data-root {root} not found — negative-control panel skipped")
    else:
        print("  [info] no --data-root: GBF panel only (pass --data-root for the facial control)")

    metric_rows: list[dict] = []
    per_mode: dict = {}
    for mode in args.modes:
        print(f"=== mode: {mode} ===")
        panels, rows, mode_summary = channel_panels_for_mode(
            feat, fmeta, gbf_cols, mode, args.level, args.n_perm, args.seed)
        metric_rows += rows
        per_mode[mode] = mode_summary
        if not args.no_plot and panels:
            try:
                plot_panels(panels, out, args.level, mode)
            except Exception as e:
                print(f"  [skip] plot {mode}: {e}")

    pd.DataFrame(metric_rows).to_csv(out / "separability_metrics.csv",
                                     index=False, float_format="%.6g")

    # channel specificity at the PRIMARY (subject) unit, per mode
    specificity = {}
    for mode, ms in per_mode.items():
        g = ms.get("gbf", {}).get("subject", {})
        f = ms.get("facial_control", {}).get("subject")
        if g.get("SR") is not None and np.isfinite(g.get("SR", np.nan)) and f:
            specificity[mode] = {
                "SR_gbf_minus_facial": float(g["SR"] - f.get("SR", np.nan)),
                "overlap_gbf_lt_facial": bool(g.get("ellipse_overlap_frac_of_min", 1.0)
                                              < f.get("ellipse_overlap_frac_of_min", 0.0)),
            }

    summary = {
        "config": vars(args),
        "gbf_features": gbf_cols, "all_features": ALL_FEATURES, "modes": args.modes,
        "unit": "subject means = PRIMARY (cross-subject claim); window = appendix",
        "per_mode": per_mode,
        "channel_specificity_subject_level": specificity or None,
        "note": ("联合分离性（20261012 改版）：主证据为**被试级**——每被试-状态一个均值点（每被试等权），"
                 "95% 置信椭圆、SR、置换检验均在被试均值上计算（置换对象为被试点，严格、无重叠窗自相关）；"
                 "窗口级点云仅作背景散点与附录度量（unit=window），两单元的 SR/overlap 数值不可直接比较"
                 "（聚合缩小态内半径）。GBF 通道（默认 [sigma,iqr] 同族经验统计量）应分离"
                 "（SR 大、overlap 小、perm p 小），面部阴性对照应几乎重叠（SR≈0）。"
                 "特征轴由代码顶部 GBF_FEATURES 指定；sigma/iqr 与 theta/k 不同源，勿混轴。"),
    }
    (out / "separability_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
