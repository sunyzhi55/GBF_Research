#!/usr/bin/env python
"""Experiment 6 — FFT frequency-domain verification (plan v3, supplementary).

Two goals, both distribution-free (no Gamma assumption):

  6a. Behavioural-fingerprint robustness (防弹衣)
      Every window's deviation series D is transformed with an FFT and the
      first `--n-coefficients` magnitude coefficients form a feature
      vector.  A K-Means library of "normal behaviour patterns" is built
      from ALL Alert windows.  The fingerprint strength of a window is
          d_min = min_j || V − C_j ||,
      the distance to the nearest normal pattern.  Expected: Fatigue
      d_min >> Alert d_min, consistent across participants.

      K-sensitivity is built in: the paired d_min conclusion is computed
      for EVERY K in --k-range (plus the primary K), so the paper can
      state "the conclusion does not depend on K" instead of defending a
      single K (the silhouette table alone does not justify K=4).

  6b. Frequency-band selectivity (机制解释)
      Normalised band-power ratios per window: LF (0.1-0.5 Hz, sustained
      anchoring), MF (0.5-2 Hz), HF (>2 Hz, physiological noise).
      Expected: LF shifts consistently while HF shows no systematic
      change (internal control against "generalized noise increase").
      Bands are reported with BIDIRECTIONAL counts (n_up / n_down) so a
      significant increase (e.g. MF) is never misread as inconsistency.

Inputs :  <results-dir>/frame_deviations.npz   (per-sequence raw drift
          series; windows are reconstructed with the SAME W/S as extraction)
Outputs:  stats/fft_dmin_subject_summary.csv  (primary K paired summary)
          stats/fft_dmin_k_sensitivity.csv    (paired summary for every K)
          stats/fft_dmin_per_subject.csv      (per-subject medians, ED table)
          stats/fft_band_tests.csv            (bidirectional band summary)
          stats/fft_k_selection.csv           (inertia + silhouette per K)
          stats/fft_notes.json
          figures/fig_fft_paired_dmin, fig_fft_psd_group,
                  fig_fft_band_heatmap, fig_fft_spectrogram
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

from analysis.fft_features import (  # noqa: E402
    band_edges,
    fft_features,
    normalized_psd,
    paired_delta_summary,
)
from analysis.gamma_window import sliding_window_starts  # noqa: E402
from analysis.nature_style import (  # noqa: E402
    ALERT_COLOR,
    FATIGUE_COLOR,
    set_nature_rc,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 6: FFT fingerprint + frequency-band selectivity")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction",
                   help="Extraction dir containing frame_deviations.npz (FatigueGuard formats)")
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment/fft")
    p.add_argument("--window-size", type=int, default=256, help="Must match the extraction")
    p.add_argument("--stride", type=int, default=128, help="Must match the extraction")
    p.add_argument("--n-coefficients", type=int, default=15, help="FFT magnitude coefficients per window")
    p.add_argument("--fps", type=float, default=30.0, help="Sampling rate (Hz) for band edges")
    p.add_argument("--k-range", type=int, nargs=2, default=(2, 8), help="K range for selection + sensitivity")
    p.add_argument("--k-default", type=int, default=4, help="Primary K (plan: 4)")
    p.add_argument("--task-mode", type=str, default="all", choices=["all", "easy", "hard"])
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-figures", action="store_true")
    return p.parse_args()


def _save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)


# ──────────────────────────────────────────────────────────────────────
# d_min analyses
# ──────────────────────────────────────────────────────────────────────


def dmin_for_k(
    alert_z: np.ndarray,
    fatigue_z: np.ndarray,
    subj_alert: np.ndarray,
    subj_fatigue: np.ndarray,
    k: int,
    seed: int,
):
    """Build a K-centre library on Alert windows and compute per-subject
    d_min medians for both states + the paired group summary."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(alert_z)
    centers = km.cluster_centers_
    d_alert = np.linalg.norm(alert_z[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    d_fatigue = np.linalg.norm(fatigue_z[:, None, :] - centers[None, :, :], axis=2).min(axis=1)
    subjects = sorted(set(subj_alert.tolist()) & set(subj_fatigue.tolist()))
    alert_medians = {s: float(np.median(d_alert[subj_alert == s])) for s in subjects}
    fatigue_medians = {s: float(np.median(d_fatigue[subj_fatigue == s])) for s in subjects}
    summary = paired_delta_summary(alert_medians, fatigue_medians, f"d_min_K{k}", seed=seed)
    return alert_medians, fatigue_medians, summary


def loo_library_check(
    alert_z: np.ndarray,
    fatigue_z: np.ndarray,
    subj_alert: np.ndarray,
    subj_fatigue: np.ndarray,
    k: int,
    seed: int,
) -> dict:
    """Rebuild the library WITHOUT the tested subject's own Alert windows."""
    from sklearn.cluster import KMeans

    subjects = sorted(set(subj_alert.tolist()) & set(subj_fatigue.tolist()))
    diffs = []
    for s in subjects:
        lib_idx = np.where(subj_alert != s)[0]
        km = KMeans(n_clusters=k, random_state=seed, n_init=5).fit(alert_z[lib_idx])
        a_loo = np.linalg.norm(alert_z[subj_alert == s][:, None, :] - km.cluster_centers_[None, :, :], axis=2).min(axis=1)
        f_loo = np.linalg.norm(fatigue_z[subj_fatigue == s][:, None, :] - km.cluster_centers_[None, :, :], axis=2).min(axis=1)
        diffs.append(float(np.median(f_loo) - np.median(a_loo)))
    diffs = np.asarray(diffs)
    return {
        "n_subjects": len(subjects),
        "n_up": int(np.sum(diffs > 0)),
        "n_down": int(np.sum(diffs < 0)),
        "delta_median": float(np.median(diffs)),
    }


# ──────────────────────────────────────────────────────────────────────
# Figures
# ──────────────────────────────────────────────────────────────────────


def fig_paired_dmin(alert_medians: dict, fatigue_medians: dict, annotation: str, stem: Path) -> None:
    import matplotlib.pyplot as plt

    subjects = sorted(set(alert_medians) & set(fatigue_medians))
    a = np.array([alert_medians[s] for s in subjects])
    f = np.array([fatigue_medians[s] for s in subjects])
    lim = max(a.max(), f.max()) * 1.1
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.plot([0, lim], [0, lim], color="0.6", linewidth=0.8, linestyle="--")
    ax.scatter(a, f, s=22, color=FATIGUE_COLOR, edgecolors="white", linewidths=0.4, zorder=4)
    ax.set_xlabel("Alert  d_min (median)")
    ax.set_ylabel("Fatigue  d_min (median)")
    ax.text(
        0.02, 0.98, annotation, transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.8", alpha=0.92),
    )
    fig.tight_layout()
    _save(fig, stem)


def fig_group_psd(freqs: np.ndarray, psd_alert: np.ndarray, psd_fatigue: np.ndarray,
                  sem_alert: np.ndarray, sem_fatigue: np.ndarray, stem: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.08, 3.2))
    ax.plot(freqs, psd_alert, color=ALERT_COLOR, lw=1.2, label="Alert (group mean)")
    ax.fill_between(freqs, psd_alert - sem_alert, psd_alert + sem_alert, color=ALERT_COLOR, alpha=0.18)
    ax.plot(freqs, psd_fatigue, color=FATIGUE_COLOR, lw=1.2, label="Fatigue (group mean)")
    ax.fill_between(freqs, psd_fatigue - sem_fatigue, psd_fatigue + sem_fatigue, color=FATIGUE_COLOR, alpha=0.18)
    for label, lo, hi, color in (
        ("LF 0.1–0.5 Hz", 0.1, 0.5, "#BDE3F0"),
        ("HF >2 Hz", 2.0, min(freqs[-1], 5.0), "#E8E8E8"),
    ):
        ax.axvspan(lo, hi, color=color, alpha=0.5, zorder=0)
    ax.set_xlim(0, min(5.0, freqs[-1]))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalised power (fraction)")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    _save(fig, stem)


def fig_band_heatmap(log_ratios: np.ndarray, subject_ids: list[str], freqs: np.ndarray, stem: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.08, 0.24 * len(subject_ids) + 1.6))
    im = ax.imshow(log_ratios, aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5,
                   extent=[float(freqs[0]), float(freqs[-1]), len(subject_ids) - 0.5, -0.5])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Participant (sorted by Δθ)")
    ax.set_yticks(range(len(subject_ids)))
    ax.set_yticklabels(subject_ids, fontsize=5)
    ax.axvline(0.5, color="k", linewidth=0.6, linestyle=":")
    ax.axvline(2.0, color="k", linewidth=0.6, linestyle=":")
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("log₂ (Fatigue / Alert power)", fontsize=6.5)
    fig.tight_layout()
    _save(fig, stem)


def fig_spectrogram(drift_alert: np.ndarray, drift_fatigue: np.ndarray, fps: float, subject: str, stem: Path) -> None:
    from scipy import signal

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.8), sharey=True)
    for ax, drift, name, color in (
        (axes[0], drift_alert, "Alert", ALERT_COLOR),
        (axes[1], drift_fatigue, "Fatigue", FATIGUE_COLOR),
    ):
        f, t, Sxx = signal.spectrogram(drift, fs=fps, nperseg=128, noverlap=64)
        ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), shading="auto", cmap="magma")
        ax.set_ylim(0, 5)
        ax.set_title(f"{name} session", fontsize=7.5, color=color)
        ax.set_xlabel("Time in session (s)")
    axes[0].set_ylabel("Frequency (Hz)")
    fig.suptitle(f"Participant {subject}: spectrogram evolution", fontsize=8, y=1.02)
    fig.tight_layout()
    _save(fig, stem)


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    set_nature_rc()

    npz_path = Path(args.results_dir) / "frame_deviations.npz"
    if not npz_path.exists():
        raise SystemExit(f"missing {npz_path}; run the extraction first (frame_deviations.npz required)")
    with np.load(npz_path) as data:
        frame_store = {k: data[k] for k in data.files}
    print(f"Frame store: {len(frame_store)} sequences | task_mode: {args.task_mode} | fps: {args.fps}")

    out_dir = Path(args.output_dir)
    stats_dir = out_dir / "stats"
    fig_dir = out_dir / "figures"
    stats_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- collect per-window FFT features + band powers ----
    feats_by_state: dict[str, list[np.ndarray]] = {"alert": [], "fatigue": []}
    subjects_by_state: dict[str, list[str]] = {"alert": [], "fatigue": []}
    psd_by_state: dict[str, list[np.ndarray]] = {"alert": [], "fatigue": []}
    band_by_state: dict[str, list[np.ndarray]] = {"alert": [], "fatigue": []}
    freqs, masks = band_edges(args.window_size, args.fps)
    n_windows_seen = 0

    for key in sorted(frame_store.keys()):
        try:
            subj, task, state = key.split("_", 2)
        except ValueError:
            continue
        if args.task_mode not in ("all", "both", "all_tasks") and task != args.task_mode:
            continue
        drift = np.asarray(frame_store[key], dtype=np.float64)
        for wi, start in enumerate(sliding_window_starts(len(drift), args.window_size, args.stride)):
            window = drift[start : start + args.window_size]
            window = window[np.isfinite(window)]
            window = window[window > 0]
            if window.size < args.window_size:
                continue
            feats_by_state[state].append(fft_features(window, args.n_coefficients))
            subjects_by_state[state].append(subj)
            psd = normalized_psd(window)
            psd_by_state[state].append(psd)
            band_by_state[state].append(np.array([psd[masks[b]].sum() for b in ("LF", "MF", "HF")]))
            n_windows_seen += 1
    if n_windows_seen == 0:
        raise SystemExit("no usable windows reconstructed — check --window-size/--stride against the extraction")

    X_alert = np.stack(feats_by_state["alert"])
    X_fatigue = np.stack(feats_by_state["fatigue"])
    subj_alert = np.array(subjects_by_state["alert"])
    subj_fatigue = np.array(subjects_by_state["fatigue"])
    print(f"Windows: alert {X_alert.shape[0]}, fatigue {X_fatigue.shape[0]} "
          f"| features: {X_alert.shape[1]} FFT coefficients")

    # ---- standardise with Alert statistics only ----
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_alert)
    alert_z = scaler.transform(X_alert)
    fatigue_z = scaler.transform(X_fatigue)

    # ---- 6a-1. K selection table (inertia + silhouette) ----
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    lib_z = np.concatenate([alert_z, fatigue_z], axis=0)
    k_lo, k_hi = args.k_range
    k_sel_rows = []
    for k in range(k_lo, k_hi + 1):
        km = KMeans(n_clusters=k, random_state=args.seed, n_init=10).fit(lib_z)
        sil = silhouette_score(lib_z, km.labels_, sample_size=min(4000, len(lib_z)), random_state=args.seed)
        k_sel_rows.append({"K": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        print(f"  K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")
    pd.DataFrame(k_sel_rows).to_csv(stats_dir / "fft_k_selection.csv", index=False, float_format="%.6f")

    # ---- 6a-2. K SENSITIVITY: paired d_min conclusion for EVERY K ----
    print("\n[d_min K-sensitivity] does the conclusion depend on K?")
    k_sens_rows = []
    primary_summary = None
    for k in range(k_lo, k_hi + 1):
        _, _, summary_k = dmin_for_k(alert_z, fatigue_z, subj_alert, subj_fatigue, k, args.seed)
        k_sens_rows.append(summary_k)
        marker = "  ← primary K" if k == args.k_default else ""
        print(f"  K={k}: d_z = {summary_k['cohen_dz']:.2f}, p = {summary_k['p_wilcoxon_two_sided']:.2e}, "
              f"up {summary_k['n_up']}/{summary_k['n_subjects']}{marker}")
        if k == args.k_default:
            primary_summary = summary_k
    pd.DataFrame(k_sens_rows).to_csv(stats_dir / "fft_dmin_k_sensitivity.csv", index=False, float_format="%.6g")

    # ---- 6a-3. primary-K details + LOO library + per-subject export ----
    alert_medians, fatigue_medians, _ = dmin_for_k(
        alert_z, fatigue_z, subj_alert, subj_fatigue, args.k_default, args.seed
    )
    summary = primary_summary
    loo = loo_library_check(alert_z, fatigue_z, subj_alert, subj_fatigue, args.k_default, args.seed)
    pd.DataFrame([summary]).to_csv(stats_dir / "fft_dmin_subject_summary.csv", index=False, float_format="%.6g")
    per_subject = pd.DataFrame({"subject_id": sorted(set(subj_alert.tolist()) & set(subj_fatigue.tolist()))})
    per_subject["dmin_alert_median"] = per_subject["subject_id"].map(alert_medians)
    per_subject["dmin_fatigue_median"] = per_subject["subject_id"].map(fatigue_medians)
    per_subject["dmin_delta"] = per_subject["dmin_fatigue_median"] - per_subject["dmin_alert_median"]
    per_subject.to_csv(stats_dir / "fft_dmin_per_subject.csv", index=False, float_format="%.6f")

    print(f"\n[d_min, primary K={args.k_default}] alert→fatigue median: "
          f"{summary['alert_median_of_medians']:.3f} → {summary['fatigue_median_of_medians']:.3f} "
          f"| p = {summary['p_wilcoxon_two_sided']:.2e} | d_z = {summary['cohen_dz']:.2f} "
          f"| up {summary['n_up']}/{summary['n_subjects']}")
    print(f"[d_min LOO library] Δ>0 for {loo['n_up']}/{loo['n_subjects']} subjects "
          f"(median Δ = {loo['delta_median']:.3f}) — own Alert windows are NOT in the library")

    # ---- 6b. band power selectivity (bidirectional reporting) ----
    band_alert = np.stack(band_by_state["alert"])
    band_fatigue = np.stack(band_by_state["fatigue"])
    band_rows = []
    band_expectations = {
        "LF": "decrease expected (anchoring loss)",
        "MF": "no directional hypothesis (observed shift target)",
        "HF": "no systematic change expected (internal control)",
    }
    for bi, band in enumerate(("LF", "MF", "HF")):
        subjects_b = sorted(set(subj_alert.tolist()) & set(subj_fatigue.tolist()))
        alert_med = {s: float(np.median(band_alert[subj_alert == s, bi])) for s in subjects_b}
        fatigue_med = {s: float(np.median(band_fatigue[subj_fatigue == s, bi])) for s in subjects_b}
        row = paired_delta_summary(alert_med, fatigue_med, band, n_boot=args.n_boot, seed=args.seed)
        row["expectation"] = band_expectations[band]
        band_rows.append(row)
        print(f"  [{band}] ↑{row['n_up']}/20 ↓{row['n_down']}/20 "
              f"| p = {row['p_wilcoxon_two_sided']:.3g} | d_z = {row['cohen_dz']:.2f} "
              f"| {band_expectations[band]}")
    pd.DataFrame(band_rows).to_csv(stats_dir / "fft_band_tests.csv", index=False, float_format="%.6g")

    notes = [
        f"模式库：全体 Alert 窗口 FFT 幅度谱（前 {args.n_coefficients} 系数，按 Alert 统计量标准化），"
        f"K-Means 主分析 K={args.k_default}；K 敏感性见 fft_dmin_k_sensitivity.csv（结论应在全部 K 上一致）；"
        f"留一被试库：{loo['n_up']}/{loo['n_subjects']} 名被试 Δ d_min > 0。",
        "频段：LF 0.1–0.5 Hz（持续锚定）、MF 0.5–2 Hz、HF >2 Hz（微眼跳/生理噪声）；"
        "功率谱归一化为占比（去 DC）；n_up/n_down 为双向计数（Fatigue 中位数高于/低于 Alert 的被试数）。",
    ]

    # ---- figures ----
    if not args.skip_figures:
        dmin_annotation = (
            f"d_min: {summary['n_up']}/{summary['n_subjects']} participants ↑\n"
            f"paired p = {summary['p_wilcoxon_two_sided']:.1e}, d_z = {summary['cohen_dz']:.2f}"
        )
        fig_paired_dmin(alert_medians, fatigue_medians, dmin_annotation, fig_dir / "fig_fft_paired_dmin")

        psd_alert_mean = np.stack(psd_by_state["alert"]).mean(axis=0)
        psd_fatigue_mean = np.stack(psd_by_state["fatigue"]).mean(axis=0)
        psd_alert_sem = np.stack(psd_by_state["alert"]).std(axis=0) / np.sqrt(len(psd_by_state["alert"]))
        psd_fatigue_sem = np.stack(psd_by_state["fatigue"]).std(axis=0) / np.sqrt(len(psd_by_state["fatigue"]))
        fig_group_psd(freqs, psd_alert_mean, psd_fatigue_mean, psd_alert_sem, psd_fatigue_sem,
                      fig_dir / "fig_fft_psd_group")

        common = sorted(set(subj_alert.tolist()) & set(subj_fatigue.tolist()))
        psd_alert_stack = np.stack(psd_by_state["alert"])
        psd_fatigue_stack = np.stack(psd_by_state["fatigue"])
        rows, row_subjects = [], []
        for s in common:
            ra = psd_alert_stack[subj_alert == s].mean(axis=0)
            rf = psd_fatigue_stack[subj_fatigue == s].mean(axis=0)
            rows.append(np.log2((rf + 1e-12) / (ra + 1e-12)))
            row_subjects.append(s)
        heat = np.stack(rows)
        theta_path = Path(args.results_dir).parent / "stats" / "delta_subject_summary.csv"
        if theta_path.exists():
            tdf = pd.read_csv(theta_path, dtype={"subject_id": str})
            tdf = tdf[(tdf.task_mode == args.task_mode) & (tdf.channel == "adf")].dropna(
                subset=["delta_median_theta"])
            order_map = {s: i for i, s in enumerate(tdf.sort_values("delta_median_theta")["subject_id"])}
            common_sorted = [s for s in common if s in order_map]
            if common_sorted:
                heat = heat[[common.index(s) for s in common_sorted]]
                row_subjects = common_sorted
        fig_band_heatmap(heat, row_subjects, freqs, fig_dir / "fig_fft_band_heatmap")

        med_subject = row_subjects[len(row_subjects) // 2] if row_subjects else common[len(common) // 2]
        drift_alert_med = None
        drift_fatigue_med = None
        for key, drift in frame_store.items():
            parts = key.split("_", 2)
            if len(parts) != 3 or parts[0] != med_subject:
                continue
            if parts[2] == "alert":
                drift_alert_med = np.concatenate([drift_alert_med, drift]) if drift_alert_med is not None else drift
            elif parts[2] == "fatigue":
                drift_fatigue_med = np.concatenate([drift_fatigue_med, drift]) if drift_fatigue_med is not None else drift
        if drift_alert_med is not None and drift_fatigue_med is not None:
            fig_spectrogram(drift_alert_med, drift_fatigue_med, args.fps, med_subject,
                            fig_dir / "fig_fft_spectrogram")

    (stats_dir / "fft_notes.json").write_text(
        json.dumps({"notes": notes, "config": {k: v for k, v in vars(args).items()}},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nOutputs written to: {out_dir.resolve()}")
    print("论文定位：6a（d_min + K 敏感性）→ Extended Data（结论不依赖 Gamma 假设、不依赖 K）；"
          "6b（LF↓/MF↑/HF 不变的频段选择性）→ Extended Data 机制解释。")


if __name__ == "__main__":
    main()
