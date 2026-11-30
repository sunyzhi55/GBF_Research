"""Joint separability (confidence ellipses) — the single home of every 2-D SR number.

This module replaces the two implementations that used to disagree:

* ``claims/separability`` (the frozen Fig-2 experiment): per-subject state **means**,
  **natural units**, task modes split, facial PCA **fitted on the n=19 gate**;
* the separability battery inside ``channel_comparison``: per-subject **medians**,
  **pooled z-score**, only the ``all`` mode, facial PCA **fitted on all subjects**.

Neither was a bug — they are four independent conventions. Rather than pick one
and silently change the paper, both are computed here and written to one table
with explicit columns::

    aggregation  mean | median
    scaling      natural | pooled_z
    pca_fit      20 (all subjects) | 19 (gate)     [facial channel only]

The paper's headline (SR 3.70 / 3.04 / 4.32, Fig 2) is the ``frozen`` convention
(mean + natural + pca_fit=19); the ``battery`` convention reproduces the old
channel table (SR 4.07 at 256/128, facial 0.13).  Both are emitted by default, so
a future manuscript can pick whichever it defends.

Channels
--------
* ``gbf``   — 2 operator features (``GBF_FEATURES``, default sigma/iqr), empirical
              statistics of the same estimator family;
* ``facial``— pooled PCA pc1/pc2 of ``facial_landmark_35`` (negative control),
              emitted twice (pca_fit 19 and 20);
* ``eye``   — upstream eye-metrics ``mean_occ`` / ``perclos_50`` (strongest facial
              state features; the "hardest" negative control).

Grids
-----
``--grids`` defaults to the three grids the old battery used (256:128, 128:64,
512:256).  At the primary grid the GBF features come from the operator table (so
the frozen numbers are reproduced bit-for-bit); at other grids they are rebuilt
from ``frame_deviations.npz`` with the frozen operator entry
(``focus_eval.rebuild_time_features``).

Units
-----
``subject`` is the PRIMARY unit (one point per subject-state, equal weight; strict
permutation), ``window`` is the appendix (autocorrelated, descriptive only).  SR /
overlap from the two units are not comparable.

Usage
-----
    python scripts/gbf.py separability --data-root <JSONL> \
        --eye-metrics-dir <EYE_METRICS_DIR> \
        --include-subjects outputs/gate/included_subjects.csv

Outputs (all inside ``outputs/separability/``)
---------------------------------------------
    metrics.csv                       one row per grid x channel x mode x unit x convention
    summary.json                      config + per-convention headline + channel specificity
    ellipses_<convention>_<mode>[_wW_sS].{png,pdf}   one multi-panel figure
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_eval as fe  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402
from analysis import focus_raw as fr  # noqa: E402
from analysis import focus_separability as fsep  # noqa: E402
from analysis import paths as P  # noqa: E402
from analysis.plotting import draw_ellipse  # noqa: E402
from analysis.subjects import load_included  # noqa: E402

# ══════════════════════════════════════════════════════════════════════
# The two GBF features used as ellipse axes (kept out of the CLI on purpose —
# they are a methodological choice, not a run-time knob).  sigma/iqr are both
# empirical distribution statistics; theta/k are Gamma-MLE parameters of a
# different estimator family and must not be mixed in one joint ellipse.
# ══════════════════════════════════════════════════════════════════════
GBF_FEATURES = ["sigma", "iqr"]
ALL_FEATURES = ["sigma", "iqr", "theta", "k", "abs_ULF", "abs_LF", "abs_MF",
                "abs_TOTAL", "abs_NOISE", "LF_frac", "MF_frac", "d_alert_abs", "d_alert_norm"]

DEFAULT_MODES = ["all", "easy", "hard"]
DEFAULT_GRIDS = ["256:128", "128:64", "512:256"]
DEFAULT_CHANNELS = ["gbf", "facial", "eye"]

#: named conventions -> (aggregation, scaling).  ``frozen`` reproduces the paper's
#: Fig 2; ``battery`` reproduces the old three-channel comparison table.
CONVENTIONS: dict[str, tuple[str, str]] = {
    "frozen": ("mean", "natural"),
    "battery": ("median", "pooled_z"),
}

FACIAL_PAIRS = {"pca_fit_19": "pc1/pc2 (fit n=19)", "pca_fit_20": "pc1/pc2 (fit n=20)"}
EYE_PAIR = ["mean_occ", "perclos_50"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Joint separability: 2-D confidence ellipses, all channels")
    p.add_argument("--features", type=str, default=f"{P.out('operator')}/operator_features_n19.csv")
    p.add_argument("--results-dir", type=str, default=P.out("extraction"),
                   help="dir holding main_frame_deviations.npz (GBF features at non-primary grids)")
    p.add_argument("--data-root", type=str, default=None,
                   help="FatigueGuard JSONL root (facial negative-control channel)")
    p.add_argument("--eye-metrics-dir", type=str, default=None,
                   help="upstream eye-metrics output dir (eye_window_features_w{W}_s{S}.csv)")
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 gate) applied to every channel")
    p.add_argument("--output-dir", type=str, default=P.out("separability"))
    p.add_argument("--channels", type=str, nargs="*", default=list(DEFAULT_CHANNELS),
                   choices=DEFAULT_CHANNELS)
    p.add_argument("--modes", type=str, nargs="*", default=list(DEFAULT_MODES))
    p.add_argument("--grids", type=str, nargs="*", default=list(DEFAULT_GRIDS),
                   help="W:S pairs; the first one is the primary grid for figures")
    p.add_argument("--conventions", type=str, nargs="*", default=list(CONVENTIONS),
                   help="named conventions: frozen (mean+natural), battery (median+pooled_z)")
    p.add_argument("--pca-fit", type=str, nargs="*", default=["19", "20"],
                   help="facial PCA fit sample(s): 19 (n=19 gate) and/or 20 (all subjects)")
    p.add_argument("--unit", type=str, nargs="*", default=["subject", "window"],
                   choices=["subject", "window"])
    p.add_argument("--plot-grids", type=str, default="primary", choices=["primary", "all"],
                   help="draw ellipse figures for the primary grid only, or for every grid")
    p.add_argument("--local-mean-size", type=int, default=16)
    p.add_argument("--landmark-dim", type=int, default=70)
    p.add_argument("--per-sample-norm", action="store_true")
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────
# point construction
# ──────────────────────────────────────────────────────────────────────
def parse_grids(specs: list[str]) -> list[tuple[int, int]]:
    grids: list[tuple[int, int]] = []
    for spec in specs:
        parts = spec.replace("x", ":").split(":")
        if len(parts) != 2:
            raise SystemExit(f"bad --grids entry {spec!r}; expected W:S")
        grids.append((int(parts[0]), int(parts[1])))
    return grids


def grid_tag(grid: tuple[int, int]) -> str:
    return f"w{grid[0]}s{grid[1]}"


def zscore(X: np.ndarray) -> np.ndarray:
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def _convention_knobs(name: str) -> tuple[str, str]:
    if name not in CONVENTIONS:
        raise SystemExit(f"unknown convention {name!r}; known: {sorted(CONVENTIONS)}")
    return CONVENTIONS[name]


def subject_points(d: pd.DataFrame, cols: list[str], mode: str, agg: str):
    """Per-subject state points (equal weight per subject), both states present."""
    sub = d if mode in ("all", "both") else d[d["task_type"] == mode]
    sub = sub.dropna(subset=cols)
    if sub.empty:
        return None, None, 0, 0
    g = sub.groupby(["subject_id", "state"], as_index=False)[cols].agg(agg)
    hi = g[g["state"] == fo.ALERT]
    lo = g[g["state"] == fo.FATIGUE]
    common = sorted(set(hi["subject_id"]) & set(lo["subject_id"]))
    hi = hi[hi["subject_id"].isin(common)].sort_values("subject_id")
    lo = lo[lo["subject_id"].isin(common)].sort_values("subject_id")
    if not common:
        return None, None, 0, 0
    return hi[cols].to_numpy(float), lo[cols].to_numpy(float), len(hi), len(lo)


def window_points(d: pd.DataFrame, cols: list[str], mode: str):
    sub = d if mode in ("all", "both") else d[d["task_type"] == mode]
    sub = sub.dropna(subset=cols)
    hi = sub[sub["state"] == fo.ALERT][cols].to_numpy(float)
    lo = sub[sub["state"] == fo.FATIGUE][cols].to_numpy(float)
    return hi, lo, len(hi), len(lo)


def apply_unit(hi, lo, scaling: str):
    """Return (x_hi, x_lo) in the requested unit / aggregation / scaling."""
    if hi is None or lo is None:
        return None, None
    if scaling == "pooled_z":
        pooled = np.vstack([hi, lo])
        z = zscore(pooled)
        hi, lo = z[:len(hi)], z[len(hi):]
    return hi, lo


def separation_or_nan(hi, lo, level: int | float, n_perm: int, seed: int) -> dict:
    nan = {"n_high": int(len(hi)) if hi is not None else 0,
           "n_low": int(len(lo)) if lo is not None else 0,
           "D_between": float("nan"), "R_high": float("nan"), "R_low": float("nan"),
           "SR": float("nan"), "SR_perm_p": float("nan"),
           "ellipse_overlap_frac_of_min": float("nan"), "ellipse_overlap_jaccard": float("nan"),
           "ellipse_overlapping": None, "area_high": float("nan"), "area_low": float("nan"),
           "ell_high": None, "ell_low": None}
    if hi is None or lo is None or hi.shape[0] < 3 or lo.shape[0] < 3:
        return nan
    return fsep.separation_summary(hi, lo, level=level, n_perm=n_perm, seed=seed)


# ──────────────────────────────────────────────────────────────────────
# channels
# ──────────────────────────────────────────────────────────────────────
def load_gbf_points(feat: pd.DataFrame, grid: tuple[int, int], primary: tuple[int, int],
                    npz_path: Path, cols: list[str]) -> pd.DataFrame | None:
    if grid == primary:
        if feat is None or feat.empty or not set(cols) <= set(feat.columns):
            return None
        return feat
    if not npz_path.exists():
        print(f"  [warn] {npz_path.name} missing -> GBF channel skipped at {grid_tag(grid)}")
        return None
    with np.load(npz_path) as z:
        store = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    return fe.rebuild_time_features(store, grid[0], grid[1])


def facial_projection(meta: pd.DataFrame, face: np.ndarray, fit_subjects: set[str] | None,
                      seed: int) -> pd.DataFrame | None:
    """Pooled PCA pc1/pc2; ``fit_subjects`` selects the PCA fitting sample."""
    from sklearn.decomposition import PCA

    if meta is None or meta.empty or face is None or face.shape[1] < 2:
        return None
    dim = min(2, face.shape[1])
    proj = np.full((face.shape[0], dim), np.nan)
    keep = np.isfinite(face).all(axis=1)
    fit_mask = keep.copy()
    if fit_subjects is not None:
        fit_mask &= meta["subject_id"].astype(str).str.zfill(2).isin(fit_subjects).to_numpy()
    if fit_mask.sum() < max(10, dim + 1):
        return None
    pca = PCA(n_components=dim, random_state=seed).fit(face[fit_mask])
    proj[keep] = pca.transform(face[keep])
    out = meta.copy()
    for i in range(dim):
        out[f"pc{i + 1}"] = proj[:, i]
    return out


def eye_table(eye_dir: str | None, grid: tuple[int, int], subjects: set[str] | None) -> pd.DataFrame | None:
    if not eye_dir:
        return None
    d = Path(eye_dir)
    cand = d / f"eye_window_features_w{grid[0]}_s{grid[1]}.csv"
    if not cand.exists() and grid == (256, 128):
        cand = d / "eye_window_features.csv"
    if not cand.exists():
        print(f"  [warn] eye grid CSV missing for {grid_tag(grid)} -> eye channel skipped")
        return None
    df = pd.read_csv(cand, dtype={"subject_id": str})
    df["subject_id"] = df["subject_id"].astype(str).str.zfill(2)
    if subjects is not None:
        df = df[df["subject_id"].isin(subjects)]
    df = df.copy()
    df["state"] = df["state"].map(lambda s: fo.FATIGUE if s in ("sleepy", "sleep", "fatigue") else fo.ALERT)
    return df


# ──────────────────────────────────────────────────────────────────────
# figure
# ──────────────────────────────────────────────────────────────────────
def _plot_panel(ax, pn, level):
    hi, lo, sep = pn["high"], pn["low"], pn["sep"]
    if hi is not None and len(hi):
        ax.scatter(hi[:, 0], hi[:, 1], s=15, color="#4C72B0", edgecolors="white",
                   linewidths=0.3, zorder=4, label="High focus")
    if lo is not None and len(lo):
        ax.scatter(lo[:, 0], lo[:, 1], s=15, color="#C44E52", edgecolors="white",
                   linewidths=0.3, zorder=4, label="Low focus")
    draw_ellipse(ax, sep.get("ell_high"), "#4C72B0")
    draw_ellipse(ax, sep.get("ell_low"), "#C44E52")
    ax.set_xlabel(pn["xlabel"]); ax.set_ylabel(pn["ylabel"])
    ax.set_title(pn["title"], fontsize=8)
    ax.legend(loc="lower right", fontsize=6.5)
    ax.text(0.02, 0.98,
            f"SR = {sep.get('SR', float('nan')):.2f}\n"
            f"overlap = {sep.get('ellipse_overlap_frac_of_min', float('nan')) * 100:.1f}%\n"
            f"p = {sep.get('SR_perm_p', float('nan')):.3g}\n"
            f"n = ({sep.get('n_high')}/{sep.get('n_low')})",
            transform=ax.transAxes, ha="left", va="top", fontsize=6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.8", alpha=0.92))


def plot_panels(panels, out_dir: Path, convention: str, mode: str, grid: tuple[int, int],
                primary: tuple[int, int]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [p for p in panels if p is not None]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4), squeeze=False)
    for ax, pn in zip(axes[0], panels):
        _plot_panel(ax, pn, 0.95)
    fig.tight_layout()
    stem = f"ellipses_{convention}_{mode}"
    if grid != primary:
        stem += f"_{grid_tag(grid)}"
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    subjects = load_included(args.include_subjects)
    if args.include_subjects and subjects is None:
        print(f"[warn] --include-subjects {args.include_subjects} unusable -> full sample")
    if subjects is not None:
        print(f"n=19 gate applied to every channel: {len(subjects)} subjects")

    grids = parse_grids(args.grids)
    primary = grids[0]
    print(f"grids={[grid_tag(g) for g in grids]} | primary={grid_tag(primary)} | "
          f"modes={args.modes} | conventions={args.conventions} | pca_fit={args.pca_fit}")

    # ---- GBF operator table (primary grid only) --------------------------
    feat = None
    fpath = Path(args.features)
    if fpath.exists():
        feat = pd.read_csv(fpath, dtype={"subject_id": str})
        if subjects is not None:
            feat = feat[feat["subject_id"].astype(str).str.zfill(2).isin(subjects)]
        print(f"Operator table: {len(feat)} windows | {feat.subject_id.nunique()} subjects")
    else:
        print(f"[warn] operator table {fpath} missing -> GBF skipped at the primary grid")
    npz_path = P.extraction_file(args.results_dir, "main", "frame_deviations.npz")

    # ---- facial raw windows, one build per grid --------------------------
    facial: dict[tuple[int, int], tuple[pd.DataFrame, np.ndarray] | None] = {}
    if "facial" in args.channels:
        if not args.data_root:
            print("[info] no --data-root -> facial channel skipped")
        else:
            root = Path(args.data_root)
            if not root.exists():
                print(f"[warn] data-root {root} not found -> facial channel skipped")
            else:
                for grid in grids:
                    meta, _dev, face = fr.fg_raw_window_table(
                        root, grid[0], grid[1], args.local_mean_size,
                        args.per_sample_norm, args.landmark_dim)
                    if face is None:
                        print(f"  [warn] facial_landmark_35 absent -> facial skipped ({grid_tag(grid)})")
                        facial[grid] = None
                    else:
                        print(f"  facial windows {grid_tag(grid)}: {len(meta)} "
                              f"({meta['subject_id'].nunique()} subjects)")
                        facial[grid] = (meta, face)

    rows: list[dict] = []
    summary: dict = {"config": vars(args), "conventions": {},
                     "unit": "subject = PRIMARY (cross-subject claim); window = appendix",
                     "conventions_note": {k: {"aggregation": v[0], "scaling": v[1]}
                                          for k, v in CONVENTIONS.items()},
                     "pairs": {"gbf": "/".join(GBF_FEATURES),
                               "facial": FACIAL_PAIRS, "eye": "/".join(EYE_PAIR)}}

    for grid in grids:
        print(f"=== grid {grid_tag(grid)} ===")
        # channel point sources for this grid
        gbf_df = load_gbf_points(feat, grid, primary, npz_path, GBF_FEATURES) if "gbf" in args.channels else None
        if gbf_df is not None and subjects is not None:
            gbf_df = gbf_df[gbf_df["subject_id"].astype(str).str.zfill(2).isin(subjects)]
        eye_df = eye_table(args.eye_metrics_dir, grid, subjects) if "eye" in args.channels else None

        facial_variants: dict[str, pd.DataFrame] = {}
        if "facial" in args.channels and facial.get(grid):
            meta, face = facial[grid]
            for fit in args.pca_fit:
                key = f"pca_fit_{fit}"
                fit_subjects = None if str(fit) == "20" else subjects
                proj = facial_projection(meta, face, fit_subjects, args.seed)
                if proj is None:
                    print(f"  [warn] facial PCA ({key}) unusable at {grid_tag(grid)}")
                    continue
                if subjects is not None:
                    proj = proj[proj["subject_id"].astype(str).str.zfill(2).isin(subjects)]
                facial_variants[key] = proj
                print(f"  facial {key}: {len(proj)} windows | {proj['subject_id'].nunique()} subjects")

        for conv in args.conventions:
            agg, scaling = _convention_knobs(conv)
            for mode in args.modes:
                panels: list[dict] = []
                # ---------- gbf ----------
                if gbf_df is not None and set(GBF_FEATURES) <= set(gbf_df.columns):
                    hi_s, lo_s, _, _ = subject_points(gbf_df, GBF_FEATURES, mode, agg)
                    hi_w, lo_w, _, _ = window_points(gbf_df, GBF_FEATURES, mode)
                    for unit, hi, lo in (("subject", hi_s, lo_s), ("window", hi_w, lo_w)):
                        if unit not in args.unit:
                            continue
                        xh, xl = apply_unit(hi, lo, scaling)
                        sep = separation_or_nan(xh, xl, args.level, args.n_perm, args.seed)
                        rows.append({"dataset": "FatigueGuard", "grid": grid_tag(grid),
                                     "channel": "gbf", "pair": "/".join(GBF_FEATURES),
                                     "mode": mode, "unit": unit,
                                     "aggregation": agg if unit == "subject" else "none",
                                     "scaling": scaling, "pca_fit": "", **sep})
                        if unit == "subject":
                            panels.append({"high": xh, "low": xl, "sep": sep,
                                           "xlabel": GBF_FEATURES[0], "ylabel": GBF_FEATURES[1],
                                           "title": f"GBF ({GBF_FEATURES[0]}/{GBF_FEATURES[1]}) {mode}"})
                            print(f"  [{conv}|{mode}|gbf|subject] SR={sep['SR']:.3f} "
                                  f"overlap={sep['ellipse_overlap_frac_of_min']*100:.1f}% "
                                  f"p={sep['SR_perm_p']:.3g}")
                # ---------- facial variants ----------
                for key, fdf in facial_variants.items():
                    pair = ["pc1", "pc2"]
                    hi_s, lo_s, _, _ = subject_points(fdf, pair, mode, agg)
                    hi_w, lo_w, _, _ = window_points(fdf, pair, mode)
                    for unit, hi, lo in (("subject", hi_s, lo_s), ("window", hi_w, lo_w)):
                        if unit not in args.unit:
                            continue
                        xh, xl = apply_unit(hi, lo, scaling)
                        sep = separation_or_nan(xh, xl, args.level, args.n_perm, args.seed)
                        rows.append({"dataset": "FatigueGuard", "grid": grid_tag(grid),
                                     "channel": "facial", "pair": "/".join(pair), "mode": mode,
                                     "unit": unit,
                                     "aggregation": agg if unit == "subject" else "none",
                                     "scaling": scaling,
                                     "pca_fit": key.split("_")[-1], **sep})
                        if unit == "subject":
                            panels.append({"high": xh, "low": xl, "sep": sep,
                                           "xlabel": "Facial PC1", "ylabel": "Facial PC2",
                                           "title": f"Facial ({key}) {mode}"})
                            print(f"  [{conv}|{mode}|facial|{key}] SR={sep['SR']:.3f} "
                                  f"overlap={sep['ellipse_overlap_frac_of_min']*100:.1f}%")
                # ---------- eye ----------
                if eye_df is not None and set(EYE_PAIR) <= set(eye_df.columns):
                    hi_s, lo_s, _, _ = subject_points(eye_df, EYE_PAIR, mode, agg)
                    hi_w, lo_w, _, _ = window_points(eye_df, EYE_PAIR, mode)
                    for unit, hi, lo in (("subject", hi_s, lo_s), ("window", hi_w, lo_w)):
                        if unit not in args.unit:
                            continue
                        xh, xl = apply_unit(hi, lo, scaling)
                        sep = separation_or_nan(xh, xl, args.level, args.n_perm, args.seed)
                        rows.append({"dataset": "FatigueGuard", "grid": grid_tag(grid),
                                     "channel": "eye", "pair": "/".join(EYE_PAIR), "mode": mode,
                                     "unit": unit,
                                     "aggregation": agg if unit == "subject" else "none",
                                     "scaling": scaling, "pca_fit": "", **sep})
                        if unit == "subject":
                            panels.append({"high": xh, "low": xl, "sep": sep,
                                           "xlabel": "mean_occ", "ylabel": "perclos_50",
                                           "title": f"Eye metrics {mode}"})
                            print(f"  [{conv}|{mode}|eye|subject] SR={sep['SR']:.3f} "
                                  f"overlap={sep['ellipse_overlap_frac_of_min']*100:.1f}%")
                # ---------- figure ----------
                draw = (not args.no_plot) and panels and (grid == primary or args.plot_grids == "all")
                if draw:
                    try:
                        plot_panels(panels, out, conv, mode, grid, primary)
                    except Exception as exc:  # pragma: no cover - plotting only
                        print(f"  [skip] plot {conv}/{mode}/{grid_tag(grid)}: {exc}")

    df = pd.DataFrame(rows)
    order = ["dataset", "grid", "channel", "pair", "mode", "unit", "aggregation",
             "scaling", "pca_fit", "n_high", "n_low", "D_between", "R_high", "R_low",
             "SR", "SR_perm_p", "ellipse_overlap_frac_of_min",
             "ellipse_overlap_jaccard", "ellipse_overlapping", "area_high", "area_low"]
    df = df[[c for c in order if c in df.columns]]
    df.to_csv(out / "metrics.csv", index=False, float_format="%.6g")
    print(f"\nmetrics rows: {len(df)} -> {out / 'metrics.csv'}")

    # ---- headline summary per convention (subject unit, primary grid) ----
    for conv in args.conventions:
        sub = df[(df.aggregation == CONVENTIONS[conv][0]) & (df.scaling == CONVENTIONS[conv][1])
                 & (df.unit == "subject") & (df.grid == grid_tag(primary))]
        per_mode = {}
        for mode in args.modes:
            mm = sub[sub["mode"] == mode]
            if mm.empty:
                continue
            rec = {}
            for (ch, pf), g in mm.groupby(["channel", "pca_fit"], dropna=False):
                key = ch if not pf else f"{ch}_{pf}"
                rec[key] = {"SR": float(g["SR"].iloc[0]),
                            "SR_perm_p": float(g["SR_perm_p"].iloc[0]),
                            "overlap": float(g["ellipse_overlap_frac_of_min"].iloc[0])}
            gbf = rec.get("gbf", {})
            facial = {k: v for k, v in rec.items() if k.startswith("facial")}
            per_mode[mode] = {
                "metrics": rec,
                "channel_specificity": {
                    "SR_gbf": gbf.get("SR"),
                    "SR_facial_by_fit": {k: v.get("SR") for k, v in facial.items()},
                    "SR_eye": rec.get("eye", {}).get("SR"),
                    "gbf_gt_all_controls": bool(
                        gbf.get("SR", 0) > max([v.get("SR", 0) for v in facial.values()] +
                                               [rec.get("eye", {}).get("SR", 0)] or [0])),
                },
            }
        summary["conventions"][conv] = {"aggregation": CONVENTIONS[conv][0],
                                        "scaling": CONVENTIONS[conv][1],
                                        "per_mode": per_mode}
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"summary -> {out / 'summary.json'}")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
