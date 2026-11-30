"""MMD metric-comparison experiment for the GBF operator (merged).

Distributional complement to the geometric compactness analysis
(``focus30_compactness.py``). Merges the three legacy ``*_MMD.py`` scripts into
the operator framework and reports, per subject and per feature representation:

  * intra-group MMD  (subject vs SAME-state leave-one-out group) -> cross-subject
    invariance within a state = **compactness** (low is good);
  * inter-group MMD  (subject vs OPPOSITE-state pooled group)    -> **state
    separability = discriminability** (high is good);
  * separability ratio = inter / intra (>1 => the representation puts a subject
    nearer its own state's group than the opposite state);
  * paired intra-vs-inter test (Wilcoxon / paired t) per state.

Representations compared (the "MMD 指标对比"):
  FROM THE OPERATOR FEATURE TABLE (per-window):
    gbf_core      [sigma, iqr]              PRIMARY — commensurate empirical pair
    gbf_time      [sigma, iqr, theta, k]    full time-domain (sensitivity)
    sigma / iqr / theta / k                 single-feature attribution baselines
    d_alert_abs / d_alert_norm / norm_spectral / all
  FROM THE RAW JSONL (per-window, via analysis.focus_raw):
    deviation     [mean, std] of the gaze-target DEVIATION DISTANCE — GBF's own
                  source signal (faithful to the original ADF_intra_inter MMD)
    facial        [mean, std] of facial_landmark_35 — the NON-GAZE negative
                  control (expected sep ~= 1: not state-separable)

By default the GBF representation is ``[sigma, iqr]``: both are computed directly
from the window samples (same estimator family), unlike the Gamma-MLE
``theta``/``k`` — see README_GBF.md §4.

Input  : --features        operator_features_n19.csv    (built by `gbf.py build`)
         --gaipat-features gaipat_operator_features.csv (focus30_cross_dataset.py)
         --include-subjects included_subjects.csv        (n=19 gate; also filters the
                         raw-JSONL deviation/facial windows, not just the table)
         --data-root       FatigueGuard JSONL (for deviation + facial reps; optional)
         --gaipat-root     GAIPAT JSONL       (for GAIPAT deviation rep; optional)
Outputs: mmd_per_subject.csv, mmd_summary.csv, mmd_summary.json,
         mmd_separability_bars.{png,pdf}
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_mmd as fm  # noqa: E402
from analysis import focus_raw as fr  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402
from data.io import load_included_subjects  # noqa: E402
from analysis.normalize import zscore as standardize  # noqa: E402
from analysis import paths as P  # noqa: E402

# representation name -> operator-table feature columns
REPRESENTATIONS: dict[str, list[str]] = {
    "gbf_core": ["sigma", "iqr"],                 # PRIMARY: commensurate empirical pair
    "gbf_time": ["sigma", "iqr", "theta", "k"],   # full time-domain (sensitivity)
    "d_alert_abs": ["d_alert_abs"],
    "d_alert_norm": ["d_alert_norm"],
    "norm_spectral": ["LF_frac", "MF_frac"],      # excluded normalised spectral shape
    # per-feature attribution baselines (single feature alone): who drives gbf_core?
    "sigma": ["sigma"],
    "iqr": ["iqr"],
    "theta": ["theta"],
    "k": ["k"],
}
RAW_REPS = ("deviation", "facial")               # computed from raw JSONL
REP_ORDER = ["deviation", "gbf_core", "gbf_time", "sigma", "iqr", "theta", "k",
             "d_alert_abs", "d_alert_norm", "norm_spectral", "facial", "all"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GBF MMD metric-comparison experiment")
    p.add_argument("--features", type=str,
                   default=f"{P.out('operator')}/operator_features_n19.csv")
    p.add_argument("--gaipat-features", type=str,
                   default=P.cross_dataset_file("w128_s64", "gaipat_operator_features.csv"))
    p.add_argument("--data-root", type=str, default=None,
                   help="FatigueGuard JSONL root (enables deviation + facial reps)")
    p.add_argument("--gaipat-root", type=str, default=None,
                   help="GAIPAT JSONL root (enables GAIPAT deviation rep)")
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 main-analysis gate); applied to the raw-JSONL "
                        "representations too, so the negative control cannot sit on n=20 next to an n=19 GBF panel")
    p.add_argument("--results-dir", type=str, default=P.out("extraction"),
                   help="dir holding main_frame_deviations.npz (channel battery GBF features)")
    p.add_argument("--output-dir", type=str, default=P.out("mmd"))
    p.add_argument("--modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--representations", type=str, nargs="*",
                   default=list(REPRESENTATIONS) + ["all"] + list(RAW_REPS))
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--gaipat-window-size", type=int, default=128)
    p.add_argument("--gaipat-stride", type=int, default=64)
    p.add_argument("--local-mean-size", type=int, default=16)
    p.add_argument("--landmark-dim", type=int, default=70)
    p.add_argument("--per-sample-norm", action="store_true",
                   help="min-max normalise each sequence's deviation (default OFF: absolute spread)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true")
    # ---- three-channel battery (merged from the old channel comparison) ----
    p.add_argument("--channels", type=str, nargs="*", default=[],
                   choices=["gbf", "facial", "eye"],
                   help="also run the per-channel MMD battery (tables only; empty = off)")
    p.add_argument("--channel-grids", type=str, nargs="*",
                   default=["256:128", "128:64", "512:256"],
                   help="window grids for the channel battery (W:S)")
    p.add_argument("--eye-metrics-dir", type=str, default=None,
                   help="upstream eye-metrics dir (eye_window_features_w{W}_s{S}.csv)")
    p.add_argument("--pool-representations", type=int, default=2000,
                   help="max_pool for the representation rows (historical default: 2000)")
    p.add_argument("--pool-channels", type=int, default=1000,
                   help="max_pool for the channel rows (historical battery default: 1000)")
    return p.parse_args()


def resolve_cols(sub: pd.DataFrame, rep: str) -> list[str]:
    if rep == "all":
        cols = fo.feature_columns(sub, ["time", "freq_abs", "freq_frac", "d_alert"])
    else:
        cols = REPRESENTATIONS.get(rep, [])
    return [c for c in cols if c in sub.columns]


def mmd_for_matrix(X, y, subjects, rep, dataset, mode, features_str, seed,
                   pool: int = 2000, channel: str = "gbf", grid: str = "w256s128"):
    """Standardise X and run the per-subject intra/inter MMD; return (rows, summary_rows)."""
    X = np.asarray(X, dtype=np.float64)
    keep = np.isfinite(X).all(axis=1)
    X, y, subjects = X[keep], np.asarray(y)[keep], np.asarray(subjects)[keep]
    if X.shape[0] < 10 or len(set(y.tolist())) < 2 or len(set(subjects.tolist())) < 3:
        return [], []
    X = standardize(X)
    sigma = fm.median_bandwidth(X, seed=seed)
    rows = fm.per_subject_mmd(X, y, subjects, sigma=sigma, seed=seed, max_pool=pool)
    if not rows:
        return [], []
    for r in rows:
        r.update({"dataset": dataset, "mode": mode, "representation": rep,
                  "channel": channel, "grid": grid, "pool": pool,
                  "n_features": int(X.shape[1]), "features": features_str, "bandwidth": sigma})
    summ = fm.summarize_mmd(rows)
    summ_rows = []
    for c, rec in summ.items():
        rec.update({"dataset": dataset, "mode": mode, "representation": rep,
                    "channel": channel, "grid": grid, "pool": pool,
                    "state": int(c), "state_name": "low_focus" if int(c) == 1 else "high_focus",
                    "n_features": int(X.shape[1]), "features": features_str})
        summ_rows.append(rec)
    lo = summ.get(1, {})
    print(f"  [{dataset:>11s} | {grid:>9s} | {mode:>4s} | {rep:>13s}] "
          f"sep={lo.get('sep_mean', float('nan')):.3f} "
          f"intra={lo.get('intra_mean', float('nan')):.4f} "
          f"inter={lo.get('inter_mean', float('nan')):.4f} "
          f"inter>intra={lo.get('inter_gt_intra_frac', float('nan'))*100:.0f}% "
          f"wilcoxon_p={lo.get('wilcoxon_p', float('nan')):.2e}")
    return rows, summ_rows


def run_operator_reps(feat, dataset, modes, reps, seed, pool: int = 2000,
                      grid: str = "w256s128"):
    rows_all, summ_all = [], []
    for mode in modes:
        sub = feat if mode in ("all", "both") else feat[feat.task_type == mode]
        if sub.empty:
            continue
        for rep in reps:
            if rep in RAW_REPS:
                continue
            cols = resolve_cols(sub, rep)
            if not cols:
                continue
            d = sub.dropna(subset=cols)
            if len(d) < 10 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
                continue
            X = d[cols].to_numpy(float)
            y = (d["state"] == fo.FATIGUE).to_numpy(int)
            s = d["subject_id"].to_numpy()
            r, sm = mmd_for_matrix(X, y, s, rep, dataset, mode, ",".join(cols), seed,
                                   pool=pool, channel="gbf", grid=grid)
            rows_all += r; summ_all += sm
    return rows_all, summ_all


def run_raw_reps(meta, dev, face, dataset, modes, reps, seed, pool: int = 2000):
    """deviation (+ facial) reps from a raw per-window table (focus_raw)."""
    rows_all, summ_all = [], []
    if meta is None or meta.empty:
        return rows_all, summ_all
    y_full = (meta["state"] == fo.FATIGUE).to_numpy(int)
    s_full = meta["subject_id"].to_numpy()
    for mode in modes:
        mask = np.ones(len(meta), bool) if mode in ("all", "both") else (meta["task_type"] == mode).to_numpy()
        if mask.sum() < 10:
            continue
        if "deviation" in reps and dev is not None and dev.shape[0] == len(meta):
            r, sm = mmd_for_matrix(dev[mask], y_full[mask], s_full[mask],
                                   "deviation", dataset, mode, "deviation_mean,deviation_std", seed,
                                   pool=pool)
            rows_all += r; summ_all += sm
        if "facial" in reps and face is not None and face.shape[0] == len(meta):
            r, sm = mmd_for_matrix(face[mask], y_full[mask], s_full[mask],
                                   "facial", dataset, mode, f"facial_landmark_mean_std[{face.shape[1]}d]",
                                   seed, pool=pool)
            rows_all += r; summ_all += sm
    return rows_all, summ_all


# ──────────────────────────────────────────────────────────────────────
# three-channel battery (merged from the former channel_comparison script)
# ──────────────────────────────────────────────────────────────────────
def parse_grids(specs) -> list[tuple[int, int]]:
    grids = []
    for spec in specs:
        parts = str(spec).replace("x", ":").split(":")
        if len(parts) != 2:
            raise SystemExit(f"bad grid {spec!r}; expected W:S")
        grids.append((int(parts[0]), int(parts[1])))
    return grids


def grid_tag(grid: tuple[int, int]) -> str:
    return f"w{grid[0]}s{grid[1]}"


def _eye_table(eye_dir, window: int, stride: int, ids) -> pd.DataFrame | None:
    if not eye_dir:
        return None
    d = Path(eye_dir)
    csv = d / f"eye_window_features_w{window}_s{stride}.csv"
    if not csv.exists() and (window, stride) == (256, 128):
        csv = d / "eye_window_features.csv"
    if not csv.exists():
        return None
    df = pd.read_csv(csv, dtype={"subject_id": str})
    df["subject_id"] = df["subject_id"].astype(str).str.zfill(2)
    df["state"] = df["state"].map(lambda x: fo.FATIGUE if x in ("sleepy", "sleep", "fatigue") else fo.ALERT)
    if ids is not None:
        df = df[df["subject_id"].isin(ids)]
    return df


def _facial_table(data_root, window: int, stride: int, local_mean_size: int,
                  per_sample_norm: bool, landmark_dim: int, ids, seed: int) -> pd.DataFrame | None:
    """Facial pc1/pc2 for one grid; PCA is fitted on ALL subjects (battery convention),
    then the n=19 gate is applied to the rows — this reproduces the historical numbers."""
    if not data_root:
        return None
    meta, _dev, face = fr.fg_raw_window_table(data_root, window, stride, local_mean_size,
                                              per_sample_norm, landmark_dim)
    if face is None or meta.empty:
        return None
    proj = fr.facial_pca_windows(face, meta, n_components=2, seed=seed)
    proj["subject_id"] = proj["subject_id"].astype(str).str.zfill(2)
    if ids is not None:
        proj = proj[proj["subject_id"].isin(ids)]
    return proj


def run_channel_battery(args, feat, ids) -> tuple[list[dict], list[dict]]:
    """MMD rows for the three channels on the battery grids (pool = --pool-channels).

    Reproduces ``channel_comparison/mmd.csv``: same grids, same pooled-z
    standardisation, same per-(grid, channel, feature-set) bandwidth, max_pool 1000.
    """
    from analysis import channel_metrics as cm

    rows_all, summ_all = [], []
    grids = parse_grids(args.channel_grids)
    npz = P.extraction_file(args.results_dir, "main", "frame_deviations.npz")
    store = None
    if npz.exists() and ("gbf" in args.channels):
        with np.load(npz) as z:
            store = {k: z[k] for k in z.files}
    for grid in grids:
        # ---- per-channel window tables for this grid ----
        tables: dict[str, pd.DataFrame | None] = {}
        if "gbf" in args.channels:
            if store is None:
                print(f"  [warn] {npz.name} missing -> gbf channel MMD skipped")
                tables["gbf"] = None
            else:
                gdf = fe_rebuild(store, grid)
                gdf["subject_id"] = gdf["subject_id"].astype(str).str.zfill(2)
                tables["gbf"] = gdf[gdf["subject_id"].isin(ids)] if ids is not None else gdf
        if "facial" in args.channels:
            tables["facial"] = _facial_table(args.data_root, grid[0], grid[1],
                                             args.local_mean_size, args.per_sample_norm,
                                             args.landmark_dim, ids, args.seed)
        if "eye" in args.channels:
            tables["eye"] = _eye_table(args.eye_metrics_dir, grid[0], grid[1], ids)

        # same feature-set selection the old battery used for MMD
        for channel, table in tables.items():
            if table is None or len(table) == 0:
                print(f"  [{grid_tag(grid)}] {channel}: skipped (no table)")
                continue
            cols_all, _pair = cm.CHANNELS[channel]
            if channel == "eye":
                sets = {"eye_all4": cols_all, "mean_occ": ["mean_occ"]}
            elif channel == "facial":
                sets = {"facial_pc12": cols_all}      # was "all" -> collided with the 13-D set
            else:
                sets = {"gbf_time": cols_all}         # was "all" -> collided with the 13-D set
            for fs_name, fs_cols in sets.items():
                fs_cols = [c for c in fs_cols if c in table.columns]
                if not fs_cols:
                    continue
                d = cm.prepare(table, fs_cols, None)
                if len(d) < 10 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
                    continue
                X = d[fs_cols].to_numpy(float)
                y = (d["state"] == fo.FATIGUE).to_numpy(int)
                s = d["subject_id"].to_numpy()
                r, sm = mmd_for_matrix(X, y, s, fs_name, "FatigueGuard", "all",
                                       ",".join(fs_cols), args.seed,
                                       pool=args.pool_channels, channel=channel,
                                       grid=grid_tag(grid))
                rows_all += r; summ_all += sm
    return rows_all, summ_all


def fe_rebuild(store, grid):
    from analysis import focus_eval as fe
    return fe.rebuild_time_features(store, grid[0], grid[1])



def plot_separability(summ_df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        from analysis.nature_style import ALERT_COLOR, FATIGUE_COLOR, set_nature_rc
        set_nature_rc()
        colors = [ALERT_COLOR, FATIGUE_COLOR]
    except Exception:
        colors = ["#4C72B0", "#C44E52"]

    # the channel battery rows (pool = --pool-channels) reuse representation names
    # across grids, so the figure shows the representation family only
    if "pool" in summ_df.columns:
        pools = sorted(summ_df["pool"].dropna().unique().tolist())
        if len(pools) > 1:
            summ_df = summ_df[summ_df["pool"] == max(pools)]
    summ_df = summ_df.drop_duplicates(subset=["dataset", "mode", "representation", "state"])
    datasets = [d for d in ["FatigueGuard", "GAIPAT"] if d in set(summ_df["dataset"])]
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 3.6), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        d = summ_df[(summ_df["dataset"] == ds) & (summ_df["mode"] == "all") & (summ_df["state"] == 1)]
        order = [r for r in REP_ORDER if r in set(d["representation"])]
        d = d.set_index("representation").reindex(order)
        x = np.arange(len(d))
        bar_colors = [colors[0] if rep in ("facial",) else colors[1] for rep in d.index]
        ax.bar(x, d["sep_mean"].to_numpy(float), yerr=d["sep_std"].to_numpy(float),
               width=0.62, color=bar_colors, alpha=0.85, capsize=3)
        ax.axhline(1.0, color="0.35", lw=0.9, ls="--")
        ax.text(len(d) - 0.4, 1.03, "sep = 1", ha="right", fontsize=6, color="0.3")
        ax.set_xticks(x)
        ax.set_xticklabels(list(d.index), rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("Separability ratio (inter / intra MMD)")
        ax.set_title(f"{ds} — MMD separability (all, low-focus)\nblue = negative control")
    fig.tight_layout()
    fig.savefig(out / "separability_bars.png", dpi=200)
    fig.savefig(out / "separability_bars.pdf")
    plt.close(fig)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    ids = load_included_subjects(args.include_subjects)
    if args.include_subjects and ids is None:
        print(f"[warn] --include-subjects {args.include_subjects} unusable — using full sample")
    rows: list[dict] = []
    summ: list[dict] = []

    # ---- FatigueGuard: operator-table reps ----
    fpath = Path(args.features)
    if fpath.exists():
        fg = pd.read_csv(fpath, dtype={"subject_id": str})
        print(f"FatigueGuard operator: {len(fg)} windows | {fg.subject_id.nunique()} subjects | {fpath.name}")
        r, s = run_operator_reps(fg, "FatigueGuard", args.modes, args.representations, args.seed,
                                 pool=args.pool_representations)
        rows += r; summ += s
    else:
        print(f"FatigueGuard operator: (skipped, {fpath} not found)")

    # ---- FatigueGuard: raw deviation + facial reps ----
    if args.data_root:
        from analysis import focus_raw as fr
        root = Path(args.data_root)
        if root.exists():
            print(f"FatigueGuard raw JSONL: {root} (deviation + facial)")
            meta, dev, face = fr.fg_raw_window_table(
                root, args.window_size, args.stride, args.local_mean_size,
                args.per_sample_norm, args.landmark_dim)
            if ids is not None:
                before = meta["subject_id"].nunique()
                mask = meta["subject_id"].astype(str).str.zfill(2).isin(ids).to_numpy()
                meta, dev = meta[mask].reset_index(drop=True), dev[mask]
                if face is not None:
                    face = face[mask]
                print(f"  raw reps: {before} -> {meta['subject_id'].nunique()} subjects (n=19 gate)")
            print(f"  raw windows: {len(meta)} | deviation {dev.shape} | "
                  f"facial {'none' if face is None else face.shape}")
            r, s = run_raw_reps(meta, dev, face, "FatigueGuard", args.modes, args.representations,
                                args.seed, pool=args.pool_representations)
            rows += r; summ += s
        else:
            print(f"FatigueGuard raw JSONL: (skipped, {root} not found)")

    # ---- GAIPAT: operator-table reps ----
    gpath = Path(args.gaipat_features)
    if gpath.exists():
        gp = pd.read_csv(gpath, dtype={"subject_id": str})
        print(f"GAIPAT operator      : {len(gp)} windows | {gp.subject_id.nunique()} subjects | {gpath.name}")
        r, s = run_operator_reps(gp, "GAIPAT", ["all"], args.representations, args.seed,
                                 pool=args.pool_representations)
        rows += r; summ += s
    else:
        print(f"GAIPAT operator      : (skipped, {gpath} not found)")

    # ---- GAIPAT: raw deviation rep (no facial channel in GAIPAT) ----
    if args.gaipat_root:
        from analysis import focus_raw as fr
        groot = Path(args.gaipat_root)
        if groot.exists():
            print(f"GAIPAT raw JSONL     : {groot} (deviation)")
            gmeta, gdev = fr.gaipat_raw_window_table(
                groot, args.gaipat_window_size, args.gaipat_stride, args.per_sample_norm)
            print(f"  raw windows: {len(gmeta)} | deviation {gdev.shape}")
            r, s = run_raw_reps(gmeta, gdev, None, "GAIPAT", ["all"], args.representations, args.seed,
                                pool=args.pool_representations)
            rows += r; summ += s
        else:
            print(f"GAIPAT raw JSONL     : (skipped, {groot} not found)")

    # ---- three-channel battery (merged from the old channel comparison) ----
    if args.channels:
        fg_table = None
        fpath2 = Path(args.features)
        if fpath2.exists():
            fg_table = pd.read_csv(fpath2, dtype={"subject_id": str})
        print(f"channel MMD battery: channels={args.channels} grids={args.channel_grids} "
              f"pool={args.pool_channels}")
        r, s = run_channel_battery(args, fg_table, ids)
        rows += r; summ += s

    if not rows:
        raise SystemExit("no MMD rows computed (need --features and/or --data-root/--gaipat-root)")

    per_df = pd.DataFrame(rows)
    per_df.to_csv(out / "per_subject.csv", index=False, float_format="%.6g")
    summ_df = pd.DataFrame(summ)
    keep = ["dataset", "mode", "representation", "channel", "grid", "pool",
            "state", "state_name", "n_subjects",
            "n_features", "intra_mean", "intra_std", "inter_mean", "inter_std",
            "sep_mean", "sep_std", "inter_gt_intra_frac", "wilcoxon_p", "ttest_t", "ttest_p", "features"]
    summ_df[[c for c in keep if c in summ_df.columns]].to_csv(
        out / "summary.csv", index=False, float_format="%.6g")

    headline: dict[str, dict] = {}
    for ds in ("FatigueGuard", "GAIPAT"):
        d = summ_df[(summ_df["dataset"] == ds) & (summ_df["mode"] == "all") & (summ_df["state"] == 1)]
        if d.empty:
            continue
        headline[ds] = {
            r["representation"]: {
                "sep_mean": float(r["sep_mean"]), "intra_mean": float(r["intra_mean"]),
                "inter_mean": float(r["inter_mean"]),
                "inter_gt_intra_frac": float(r["inter_gt_intra_frac"]),
                "wilcoxon_p": float(r.get("wilcoxon_p", np.nan)),
            } for _, r in d.iterrows()
        }
    summary = {
        "config": vars(args),
        "headline_all_mode_low_focus": headline,
        "note": ("intra-group MMD 低 = 跨对象同态不变（紧致性）；inter-group MMD 高 = 状态可分（可区分性）；"
                 "separability=inter/intra>1 表示表征把被试拉近本状态组、推离对状态组。"
                 "deviation = 偏差距离本身（GBF 源信号，逐窗 [mean,std]）；facial = 非注视阴性对照"
                 "（facial_landmark_35，预期 sep≈1、不显著）。GBF 默认表征 [sigma,iqr] 为同族经验统计量"
                 "（避免与 Gamma-MLE 的 theta/k 混用）。"),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    if not args.no_plot:
        try:
            plot_separability(summ_df, out)
        except Exception as e:
            print(f"  [skip] plot: {e}")

    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
