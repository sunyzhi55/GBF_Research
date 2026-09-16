"""Core-experiment figures (plan v3, supervisor 20260831).

  fig1  Single-subject distribution shift: Alert vs Fatigue histograms
        with maximum-likelihood Gamma fits  -> "the distribution changed".
  fig2  Forest plot: per-participant Δθ medians with 95% bootstrap CIs
        -> "the widening drift is cross-individually consistent" (core fig 1).
  fig3  Confidence ellipses: (a) ADF channel vs (b) facial-appearance
        negative control -> "modality specificity" (descriptive).
  fig5  LOSO linear-SVM accuracy by feature condition (Δ / absolute / facial).
  (fig4 — DANN decoupling bars + t-SNE — lives in the DANN script.)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib import patches
from scipy import stats as sps

from analysis.nature_style import (
    ALERT_COLOR,
    DOUBLE_COL,
    FATIGUE_COLOR,
    NEUTRAL_DARK,
    ONE_POINT_FIVE_COL,
    add_panel_label,
    save_fig,
)


def _draw_ellipse(ax, ell: dict, color: str, label: str | None = None, alpha_fill: float = 0.18) -> None:
    e = patches.Ellipse(
        xy=(ell["mu"][0], ell["mu"][1]),
        width=ell["width"],
        height=ell["height"],
        angle=ell["angle"],
        facecolor=color,
        edgecolor=color,
        alpha=alpha_fill,
        linewidth=1.1,
        label=label,
    )
    ax.add_patch(e)
    ax.plot(ell["mu"][0], ell["mu"][1], marker="o", color=color, markersize=4, zorder=5)


def checkpoint_histogram(
    subject_id: str,
    task_type: str,
    drift_alert: np.ndarray,
    drift_fatigue: np.ndarray,
    out_path,
) -> None:
    """Experiment-1 checkpoint (do-thing.md): raw deviation histograms of one
    participant, Alert vs Fatigue, with MLE Gamma fits — "窄高 -> 宽矮"."""
    import matplotlib.pyplot as plt

    from analysis.gamma_window import fit_gamma_mle
    from analysis.nature_style import set_nature_rc

    set_nature_rc()
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.8))
    for ax, drift, color, name in (
        (axes[0], drift_alert, ALERT_COLOR, "Alert"),
        (axes[1], drift_fatigue, FATIGUE_COLOR, "Fatigue"),
    ):
        drift = np.asarray(drift, dtype=float)
        drift = drift[np.isfinite(drift)]
        drift = drift[drift > 0]
        ax.hist(drift, bins=60, density=True, color=color, alpha=0.5, edgecolor="none")
        k, theta, _, _, _, _ = fit_gamma_mle(drift)
        if np.isfinite(k):
            x = np.linspace(1e-6, np.percentile(drift, 99.5) * 1.3, 400)
            ax.plot(x, sps.gamma.pdf(x, k, scale=theta), color=color, lw=1.4)
            ax.set_title(f"{name}: k={k:.2f}, θ={theta:.2f}", fontsize=8)
        else:
            ax.set_title(f"{name}: fit failed", fontsize=8)
        ax.set_xlabel("Deviation (px)")
        ax.set_ylabel("Density")
        add_panel_label(ax, name[0].lower())
    fig.suptitle(f"Checkpoint — participant {subject_id} ({task_type})", fontsize=8, y=1.02)
    fig.tight_layout()
    from pathlib import Path as _Path

    out_path = _Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def fig1_distribution_shift(
    raw_alert: np.ndarray,
    raw_fatigue: np.ndarray,
    fit_alert: tuple[float, float],
    fit_fatigue: tuple[float, float],
    window_mean_alert: tuple[float, float] | None,
    window_mean_fatigue: tuple[float, float] | None,
    subject_label: str,
    task_label: str,
    stem,
    wmean_label: str = "window-mean",
):
    """Panel a: alert histogram + Gamma pdf; panel b: fatigue. Annotate k/theta."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, DOUBLE_COL * 0.42))
    units = "px"
    for ax, raw, fit, wmean, color, lab, panel in (
        (axes[0], raw_alert, fit_alert, window_mean_alert, ALERT_COLOR, "Alert", "a"),
        (axes[1], raw_fatigue, fit_fatigue, window_mean_fatigue, FATIGUE_COLOR, "Fatigue", "b"),
    ):
        raw = np.asarray(raw, dtype=float)
        raw = raw[np.isfinite(raw)]
        raw = raw[raw > 0]
        k, theta = fit
        if raw.size:
            ax.hist(
                raw,
                bins=60,
                density=True,
                color=color,
                alpha=0.45,
                edgecolor="none",
            )
        if np.isfinite(k) and np.isfinite(theta):
            x = np.linspace(1e-6, np.percentile(raw, 99.5) * 1.3 if raw.size else theta * k * 6, 400)
            pdf = sps.gamma.pdf(x, k, loc=0.0, scale=theta)
            ax.plot(x, pdf, color=color, linewidth=1.4, label="Gamma fit (MLE)")
        k_str = f"{k:.2f}" if np.isfinite(k) else "—"
        th_str = f"{theta:.2f}" if np.isfinite(theta) else "—"
        annot = f"k = {k_str}\nθ = {th_str} {units}"
        if wmean is not None and np.all(np.isfinite(wmean)):
            annot += f"\n{wmean_label}:\nk = {wmean[0]:.2f}, θ = {wmean[1]:.2f}"
        ax.text(
            0.97,
            0.97,
            annot,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.8", alpha=0.9),
        )
        ax.set_xlabel(f"Gaze-target deviation ({units})")
        ax.set_ylabel("Probability density")
        ax.set_title(f"{lab} state")
        ax.legend(loc="center right", fontsize=6)
        add_panel_label(ax, panel)
    fig.suptitle(
        f"Participant {subject_label} ({task_label} task)",
        fontsize=7.5,
        y=1.02,
    )
    fig.tight_layout()
    return save_fig(fig, stem)


def fig2_forest_plot(
    subject_ids: Sequence[str],
    delta_medians: np.ndarray,
    ci_low: np.ndarray,
    ci_high: np.ndarray,
    annotation: str,
    stem,
    xlabel: str = "Δθ  (Fatigue window − Alert baseline)",
):
    """Main Figure 2 (plan v3): per-participant forest plot of the Δθ
    median with 95% bootstrap CIs; the vertical line marks zero.

    Points whose CI excludes zero are filled, otherwise open — the
    visual statement of the ≥18/20 direction-consistency criterion.
    """
    import matplotlib.pyplot as plt

    n = len(subject_ids)
    y = np.arange(n)[::-1]  # first subject on top
    delta_medians = np.asarray(delta_medians, dtype=float)
    ci_low = np.asarray(ci_low, dtype=float)
    ci_high = np.asarray(ci_high, dtype=float)
    significant = (ci_low > 0) | (ci_high < 0)

    fig, ax = plt.subplots(figsize=(ONE_POINT_FIVE_COL, ONE_POINT_FIVE_COL * 1.05))
    ax.axvline(0.0, color="0.35", linewidth=0.8, linestyle="--", zorder=1)
    for yi, lo, hi in zip(y, ci_low, ci_high):
        ax.plot([lo, hi], [yi, yi], color="0.55", linewidth=0.9, zorder=2)
    for xi, yi, sig in zip(delta_medians, y, significant):
        ax.scatter(
            xi,
            yi,
            s=22,
            facecolor=FATIGUE_COLOR if sig else "white",
            edgecolor=FATIGUE_COLOR,
            linewidths=0.9,
            zorder=4,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([str(s) for s in subject_ids], fontsize=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Participant")
    ax.text(
        0.02,
        0.98,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.92),
    )
    fig.tight_layout()
    return save_fig(fig, stem)


def fig5_loso_bars(
    conditions: Sequence[str],
    accuracies: Sequence[float],
    annotation: str,
    stem,
    chance: float = 0.5,
    ylabel: str = "LOSO accuracy (windows)",
    colors: Sequence[str] | None = None,
):
    """Main Figure 5 (plan v3): LOSO linear-SVM accuracy by feature condition."""
    import matplotlib.pyplot as plt

    n = len(conditions)
    x = np.arange(n)
    if colors is None:
        colors = [ALERT_COLOR, NEUTRAL_DARK, FATIGUE_COLOR][:n]
    fig, ax = plt.subplots(figsize=(ONE_POINT_FIVE_COL, ONE_POINT_FIVE_COL * 0.7))
    bars = ax.bar(x, np.asarray(accuracies, dtype=float), width=0.55, color=list(colors), alpha=0.9)
    for xi, acc in zip(x, accuracies):
        ax.text(xi, float(acc) + 0.015, f"{float(acc)*100:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(chance, color="0.4", linewidth=0.8, linestyle="--")
    ax.text(n - 0.45, chance + 0.012, f"chance = {chance*100:.0f}%", fontsize=6, ha="right", color="0.3")
    ax.set_xticks(x)
    ax.set_xticklabels(list(conditions), fontsize=6.5)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.08)
    ax.text(
        0.02,
        0.98,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.92),
    )
    fig.tight_layout()
    return save_fig(fig, stem)


def fig3_confidence_ellipses(
    adf_alert: np.ndarray,
    adf_fatigue: np.ndarray,
    adf_ell_alert: dict,
    adf_ell_fatigue: dict,
    adf_annotation: str,
    facial_alert: np.ndarray | None,
    facial_fatigue: np.ndarray | None,
    facial_ell_alert: dict | None,
    facial_ell_fatigue: dict | None,
    facial_annotation: str | None,
    stem,
    log_axes: bool = False,
):
    """(a) ADF ellipses in (k, theta); (b) facial PCA ellipses (negative control).

    ``log_axes`` redraws panel (a) in log10 space (supervisor contingency:
    theta estimates spanning orders of magnitude can crowd linear axes).
    Points/ellipses/annotations must then be pre-computed in log space.
    """
    import matplotlib.pyplot as plt

    n_panels = 2 if facial_alert is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(DOUBLE_COL, DOUBLE_COL * 0.52))
    axes = np.atleast_1d(axes)

    x_label = "log10(shape parameter k̂)" if log_axes else "Shape parameter k̂"
    y_label = "log10(scale parameter θ̂)" if log_axes else "Scale parameter θ̂"

    ax = axes[0]
    ax.scatter(adf_alert[:, 0], adf_alert[:, 1], s=15, color=ALERT_COLOR, label="Alert", zorder=4, edgecolors="white", linewidths=0.3)
    ax.scatter(adf_fatigue[:, 0], adf_fatigue[:, 1], s=15, color=FATIGUE_COLOR, label="Fatigue", zorder=4, edgecolors="white", linewidths=0.3)
    _draw_ellipse(ax, adf_ell_alert, ALERT_COLOR)
    _draw_ellipse(ax, adf_ell_fatigue, FATIGUE_COLOR)
    ax.text(
        0.02,
        0.98,
        adf_annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.92),
    )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title("Gaze-target deviation (ADF)")
    ax.legend(loc="lower right")
    add_panel_label(ax, "a")

    if n_panels == 2:
        ax = axes[1]
        ax.scatter(facial_alert[:, 0], facial_alert[:, 1], s=15, color=ALERT_COLOR, label="Alert", zorder=4, edgecolors="white", linewidths=0.3)
        ax.scatter(facial_fatigue[:, 0], facial_fatigue[:, 1], s=15, color=FATIGUE_COLOR, label="Fatigue", zorder=4, edgecolors="white", linewidths=0.3)
        _draw_ellipse(ax, facial_ell_alert, ALERT_COLOR)
        _draw_ellipse(ax, facial_ell_fatigue, FATIGUE_COLOR)
        ax.text(
            0.02,
            0.98,
            facial_annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.92),
        )
        ax.set_xlabel("Facial PC 1")
        ax.set_ylabel("Facial PC 2")
        ax.set_title("Facial appearance features (negative control)")
        ax.legend(loc="lower right")
        add_panel_label(ax, "b")

    fig.tight_layout()
    return save_fig(fig, stem)
