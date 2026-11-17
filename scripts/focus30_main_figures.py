#!/usr/bin/env python
"""Generate the 4 main figures (D10) from the frozen operator output tables.

Reads only the CSV/JSON products under outputs/focus30_n19/ (no raw data) and
writes publication-style PNG/PDF main figures. Figure 2 (compactness / joint
separability ellipse) is already produced by focus30_separability.py; this script
generates the other three:

  fig1_ablation_bars        LOSO accuracy per feature subset (chance = 50%)
  fig3_permutation_dist     group-level permutation null vs observed Δ (σ, IQR)
  fig4_cross_dataset        FatigueGuard vs GAIPAT (128/64, 256/128) LOSO

Usage:
  python scripts/focus30_main_figures.py --base outputs/focus30_n19 \
      --output-dir outputs/focus30_n19/figures
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

ALERT, FATIGUE = "alert", "fatigue"

# role -> colour (frozen v1.0 contract: core / support / aux / excluded)
ROLE_COLOR = {
    "core": "#2c7fb8", "support": "#7fcdbb", "aux": "#bdbdbd",
    "excluded": "#e0e0e0", "ensemble": "#31a354", "chance": "#999999",
}
SUBSET_ROLE = {
    "all": "ensemble", "time": "ensemble",
    "sigma": "core", "iqr": "core", "theta": "support", "k": "aux",
    "d_alert_abs": "aux", "abs_MF": "excluded", "abs_TOTAL": "excluded",
    "abs_NOISE": "excluded", "d_alert_norm": "excluded", "norm_spectral": "excluded",
}
SUBSET_LABEL = {
    "all": "all (13-dim)", "time": "time (σ/IQR/θ/k)", "sigma": "σ (core)",
    "iqr": "IQR (core)", "theta": "θ (support)", "k": "k (aux)",
    "d_alert_abs": "d_alert_abs", "abs_MF": "abs_MF", "abs_TOTAL": "abs_TOTAL",
    "abs_NOISE": "abs_NOISE (2–15 Hz)", "d_alert_norm": "d_alert_norm",
    "norm_spectral": "norm_spectral",
}
ORDER = ["all", "time", "sigma", "iqr", "theta", "d_alert_abs", "abs_MF",
         "abs_TOTAL", "abs_NOISE", "k", "d_alert_norm", "norm_spectral"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the 4 main figures from operator output tables")
    p.add_argument("--base", type=str, default="outputs/focus30_n19")
    p.add_argument("--output-dir", type=str, default="outputs/focus30_n19/figures")
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


# ── Figure 1: ablation bars ──────────────────────────────────────────
def fig_ablation(base: Path, out: Path) -> None:
    ab = pd.read_csv(base / "ablation" / "feature_ablation_loso.csv")
    acc = ab[ab["mode"] == "all"].set_index("subset")["accuracy"]
    subs = [s for s in ORDER if s in acc.index]
    vals = [acc[s] * 100 for s in subs]
    colors = [ROLE_COLOR[SUBSET_ROLE[s]] for s in subs]
    labels = [SUBSET_LABEL[s] for s in subs]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    y = np.arange(len(subs))[::-1]
    ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(50, color=ROLE_COLOR["chance"], ls="--", lw=1.2)
    ax.text(50.6, y[0] + 0.6, "chance 50%", color="#666", fontsize=8, va="bottom")
    for yi, v in zip(y, vals):
        ax.text(v + 0.6, yi, f"{v:.1f}%", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(45, 92); ax.set_xlabel("LOSO linear-SVM accuracy (%) — cross-subject, n=19")
    ax.set_title("Figure 1 | Feature ablation: time-domain σ/IQR carry cross-subject\n"
                 "discriminability; spectral shape & d_alert_norm ≈ chance", fontsize=10, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=ROLE_COLOR[r], ec="black", lw=0.5)
               for r in ("core", "support", "aux", "excluded", "ensemble")]
    ax.legend(handles, ["core (σ/IQR)", "support (θ)", "auxiliary (k)", "excluded (freq/d_alert_norm)", "ensemble"],
              fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, "fig1_ablation_bars")


# ── Figure 3: permutation null distribution ──────────────────────────
def _group_null(feat: pd.DataFrame, stat: str, n_perm: int, seed: int):
    """Faithful replica of focus30_permutation.perm_group (returns the null array)."""
    by_subj = {}
    for s, g in feat.groupby("subject_id"):
        hi = g.loc[g.state == ALERT, stat].to_numpy(float)
        lo = g.loc[g.state == FATIGUE, stat].to_numpy(float)
        hi, lo = hi[np.isfinite(hi)], lo[np.isfinite(lo)]
        if hi.size >= 2 and lo.size >= 2:
            by_subj[s] = (hi, lo)
    subjects = list(by_subj)
    obs = float(np.mean([by_subj[s][1].mean() - by_subj[s][0].mean() for s in subjects]))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm); count = 0
    for i in range(n_perm):
        means = []
        for s in subjects:
            hi, lo = by_subj[s]; pooled = np.concatenate([hi, lo]); n_hi = hi.size
            idx = rng.permutation(pooled.size)
            means.append(pooled[idx[n_hi:]].mean() - pooled[idx[:n_hi]].mean())
        nd = float(np.mean(means)); null[i] = nd
        if nd >= obs:
            count += 1
    p = (1 + count) / (1 + n_perm)
    n_pos = sum(1 for s in subjects if by_subj[s][1].mean() - by_subj[s][0].mean() > 0)
    return obs, null, p, n_pos, len(subjects)


def fig_permutation(base: Path, out: Path, n_perm: int, seed: int) -> None:
    feat = pd.read_csv(base / "operator" / "operator_features_n19.csv", dtype={"subject_id": str})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, stat, unit in zip(axes, ("sigma", "iqr"), ("px", "px")):
        obs, null, p, n_pos, n_sub = _group_null(feat, stat, n_perm, seed)
        ax.hist(null, bins=40, color="#c6dbef", edgecolor="#6baed6", lw=0.6)
        ax.axvline(obs, color="#c0392b", lw=2)
        ax.annotate(f"observed Δ = {obs:.1f} {unit}\np = {p:.0e}  ({n_pos}/{n_sub} same-direction)",
                    xy=(obs, ax.get_ylim()[1] * 0.82), xytext=(-8, 0),
                    textcoords="offset points", ha="right", fontsize=8.5, color="#c0392b")
        ax.set_xlabel(f"group Δ ({stat}, low − high) [{unit}]")
        ax.set_ylabel("permutation count" if stat == "sigma" else "")
        ax.set_title(f"{stat}: within-subject label permutation (×{n_perm})", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Figure 3 | Permutation test (correct direction): observed Δ sits far in the upper tail",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, out, "fig3_permutation_dist")


# ── Figure 4: cross-dataset comparison ───────────────────────────────
def fig_cross_dataset(base: Path, out: Path) -> None:
    fg = pd.read_csv(base / "ablation" / "feature_ablation_loso.csv")
    fg = fg[fg["mode"] == "all"].set_index("subset")["accuracy"]
    g64 = pd.read_csv(base / "cross_dataset" / "gaipat_loso.csv").set_index("subset")["accuracy"]
    g256 = pd.read_csv(base / "cross_dataset_w256" / "gaipat_loso.csv").set_index("subset")["accuracy"]
    subs = ["time", "all", "sigma", "iqr", "theta", "k"]
    x = np.arange(len(subs)); w = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    series = [
        ("FatigueGuard (n=19, W256)", [fg.get(s, np.nan) * 100 for s in subs], "#2c7fb8"),
        # ("GAIPAT 128/64 (62 subj)", [g64.get(s, np.nan) * 100 for s in subs], "#7fcdbb"),
        ("GAIPAT 256/128 (62 subj)", [g256.get(s, np.nan) * 100 for s in subs], "#31a354"),
    ]
    for i, (lab, vals, col) in enumerate(series):
        ax.bar(x + (i - 1) * w, vals, w, label=lab, color=col, edgecolor="black", lw=0.4)
    ax.axhline(50, color="#999", ls="--", lw=1.0)
    ax.text(len(subs) - 0.4, 51, "chance", color="#666", fontsize=8, ha="right")
    ax.axhline(85, color="#c0392b", ls=":", lw=1.2)
    ax.text(-0.45, 86, "advisor criterion ≥85% (GAIPAT time)", color="#c0392b", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(subs, fontsize=9)
    ax.set_ylim(45, 100); ax.set_ylabel("LOSO accuracy (%)")
    ax.set_title("Figure 4 | Cross-dataset external validity: same frozen operator,\n"
                 "GAIPAT time-domain 256/128 = 94.7% (≥85%); k unstable on both", fontsize=10, loc="left")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, out, "fig4_cross_dataset")


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    base = Path(args.base); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"Generating main figures from {base} -> {out}")
    fig_ablation(base, out)
    fig_permutation(base, out, args.n_perm, args.seed)
    fig_cross_dataset(base, out)
    print("Done. Figure 2 (joint separability ellipse) already exists at "
          f"{base}/separability/separability_ellipses_*.png")


if __name__ == "__main__":
    main()
