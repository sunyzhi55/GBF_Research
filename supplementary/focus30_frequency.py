#!/usr/bin/env python
"""30 Hz native frequency-domain pipeline (supervisor plan 20260914).

Covers four P0 nodes in one pass over the per-segment 30 Hz deviation series:

  §12.4  Frequency redistribution H2''
         Welch (fs=30, nperseg 512/1024/2048, 50 % overlap, Hann) ABSOLUTE
         band power: ULF<0.1, LF 0.1-0.5, MF 0.5-2, TOTAL 0.1-2 Hz, and the
         2-15 Hz noise-sensitive band (REPORT ONLY). Paired Wilcoxon
         (low- vs high-focus) + Cohen's dz + bidirectional counts.
         Verdict: LF down & consistent, MF up & consistent, TOTAL 0.1-2 Hz
         NOT significantly inflated.

  §12.5  D_alert (renamed d_min)
         Per-Welch-window 0.1-2 Hz frequency vector, standardised with
         HIGH-FOCUS statistics, K-Means library on high-focus windows
         (K=4 primary, K=2-8 robustness), D_alert = distance to the nearest
         high-focus centre; per-subject median; leave-one-subject-out library.

  §12.6  Window-level condition-label permutation for ΔLF (10,000 perms)
         One-tailed p per subject + a group-level permutation that reassigns
         window labels within each subject (preserving block sizes).

  §12.11 LOSO on the window frequency vector (linear SVM, 19 train / 1 test).

Input  : <results-dir>/frame_deviations.npz  (keys "{subj}_{task}_{state}",
         state in {alert=high-focus, fatigue=low-focus}; 30 Hz native drift)
Outputs: <output-dir>/{band_abs_power.csv, band_tests.csv,
         d_alert_*.csv, permutation_dLF.csv, loso_freq_features.csv,
         freq_summary.json, figures/...}

This script is fully independent of the deprecated W=256 short-time-FFT
pipeline (scripts/fft_fingerprint_analysis.py); do NOT mix their numbers.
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

from analysis import focus_freq as ff  # noqa: E402
from analysis.fft_features import paired_delta_summary  # noqa: E402
from analysis.nature_style import ALERT_COLOR, FATIGUE_COLOR, set_nature_rc  # noqa: E402

BAND_ORDER = ("ULF", "LF", "MF", "TOTAL", "NOISE")
EXPECTED = {"LF": "decrease", "MF": "increase", "TOTAL": "none", "ULF": "none", "NOISE": "none"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="30 Hz frequency redistribution + D_alert + permutation (20260914 §12.4-12.6/12.11)")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction",
                   help="dir containing frame_deviations.npz (from extract_gamma_params.py)")
    p.add_argument("--output-dir", type=str, default="outputs/focus30/frequency")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--nperseg-main", type=int, default=1024,
                   help="PRIMARY Welch window length in samples, runtime-specifiable "
                        "(duration = nperseg/fps s; plan default 1024 = 34.13 s @30Hz). "
                        "Auto-added to --nperseg-choices if absent.")
    p.add_argument("--nperseg-choices", type=int, nargs="*", default=[512, 1024, 2048],
                   help="robustness window lengths in samples (plan: 512/1024/2048)")
    p.add_argument("--k-default", type=int, default=4)
    p.add_argument("--k-range", type=int, nargs=2, default=(2, 8))
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--task-modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-figures", action="store_true")
    return p.parse_args()


def load_frame_store(results_dir: Path) -> dict:
    npz = results_dir / "frame_deviations.npz"
    if not npz.exists():
        raise SystemExit(f"missing {npz}; run scripts/extract_gamma_params.py first")
    with np.load(npz) as data:
        store = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    parsed = {}
    for key, sig in store.items():
        parts = key.split("_", 2)
        if len(parts) != 3:
            continue
        subj, task, state = parts
        if state not in (ff.ALERT, ff.FATIGUE):
            continue
        sig = sig[np.isfinite(sig)]
        if sig.size >= 16:
            parsed[(subj, task, state)] = sig
    if not parsed:
        raise SystemExit("no usable segments in frame_deviations.npz")
    return parsed


def segments_for_mode(store: dict, mode: str) -> dict:
    """{(subj, state): signal} for a task mode. 'all' concatenates easy+hard."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for (subj, task, state), sig in store.items():
        if mode not in ("all", "both") and task != mode:
            continue
        key = (subj, state)
        out[key] = np.concatenate([out[key], sig]) if key in out else sig
    return out


# ──────────────────────────────────────────────────────────────────────
# §12.4 segment-level absolute band power
# ──────────────────────────────────────────────────────────────────────


def segment_band_table(store: dict, fps: float, nperseg_choices: list[int]) -> pd.DataFrame:
    rows = []
    for (subj, task, state), sig in store.items():
        for nperseg in nperseg_choices:
            freqs, psd = ff.welch_segment_psd(sig, fps, nperseg=nperseg)
            powers = ff.band_powers(freqs, psd)
            fracs = ff.normalized_fractions(freqs, psd)
            rows.append({
                "subject_id": subj, "task_type": task, "state": state, "nperseg": nperseg,
                **{f"abs_{b}": powers[b] for b in BAND_ORDER},
                **fracs,
                "n_frames": int(sig.size),
            })
    return pd.DataFrame(rows)


def per_subject_mode_values(band_df: pd.DataFrame, mode: str, col: str, nperseg: int) -> dict:
    """{(subj, state): value} for a task mode; 'all' averages easy+hard."""
    sub = band_df[band_df["nperseg"] == nperseg]
    if mode not in ("all", "both"):
        sub = sub[sub["task_type"] == mode]
    grp = sub.groupby(["subject_id", "state"])[col].mean()
    return {(s, st): float(v) for (s, st), v in grp.items()}


def paired_band_tests(band_df: pd.DataFrame, modes: list[str], nperseg_choices: list[int],
                      seed: int) -> list[dict]:
    rows = []
    for mode in modes:
        for nperseg in nperseg_choices:
            for band in BAND_ORDER:
                col = f"abs_{band}"
                vals = per_subject_mode_values(band_df, mode, col, nperseg)
                subj = sorted({s for (s, st) in vals if st == ff.ALERT}
                              & {s for (s, st) in vals if st == ff.FATIGUE})
                if len(subj) < 3:
                    continue
                high = {s: vals[(s, ff.ALERT)] for s in subj}
                low = {s: vals[(s, ff.FATIGUE)] for s in subj}
                summ = paired_delta_summary(high, low, band, n_boot=2000, seed=seed)
                exp = EXPECTED[band]
                # one-sided p in the expected direction
                if exp == "decrease":
                    p_dir = summ["p_down"]
                elif exp == "increase":
                    p_dir = summ["p_up"]
                else:
                    p_dir = float("nan")
                rows.append({
                    "task_mode": mode, "nperseg": nperseg, "band": band, "expected": exp,
                    "n_subjects": summ["n_subjects"],
                    "high_median": summ["alert_median_of_medians"],
                    "low_median": summ["fatigue_median_of_medians"],
                    "delta_median": summ["delta_median_of_medians"],
                    "n_up": summ["n_up"], "n_down": summ["n_down"],
                    "p_two_sided": summ["p_wilcoxon_two_sided"],
                    "p_expected_dir": p_dir,
                    "p_up": summ["p_up"], "p_down": summ["p_down"],
                    "cohen_dz": summ["cohen_dz"],
                })
    return rows


def freq_redistribution_verdict(tests: pd.DataFrame, nperseg_main: int, alpha: float) -> dict:
    """H2'' decision on the primary window length, 'all' mode."""
    def get(band):
        r = tests[(tests.task_mode == "all") & (tests.nperseg == nperseg_main) & (tests.band == band)]
        return r.iloc[0] if len(r) else None
    lf, mf, tot = get("LF"), get("MF"), get("TOTAL")
    out = {"nperseg_main": nperseg_main, "alpha": alpha}
    if lf is None or mf is None or tot is None:
        out["verdict"] = "INSUFFICIENT_DATA"
        return out
    lf_down = (lf["expected"] == "decrease") and (lf["p_expected_dir"] < alpha) and (lf["n_down"] > lf["n_up"])
    mf_up = (mf["p_expected_dir"] < alpha) and (mf["n_up"] > mf["n_down"])
    # TOTAL inflation = a significant INCREASE in 0.1-2 Hz absolute power
    total_inflated = bool(tot["p_up"] < alpha and tot["n_up"] > tot["n_down"])
    out.update({
        "LF_abs_down_significant": bool(lf_down), "LF_n_down": int(lf["n_down"]), "LF_p": float(lf["p_expected_dir"]),
        "MF_abs_up_significant": bool(mf_up), "MF_n_up": int(mf["n_up"]), "MF_p": float(mf["p_expected_dir"]),
        "TOTAL_0p1_2Hz_inflated": total_inflated, "TOTAL_p_up": float(tot["p_up"]),
    })
    if lf_down and mf_up and not total_inflated:
        out["verdict"] = "SUPPORT_REDISTRIBUTION"
    elif total_inflated:
        out["verdict"] = "DOWNGRADE_GENERAL_DEGRADATION"  # §14.4 情景 B
    elif lf_down and not mf_up:
        out["verdict"] = "WEAK_H2_LF_ONLY"
    else:
        out["verdict"] = "NOT_SUPPORTED"
    return out


# ──────────────────────────────────────────────────────────────────────
# §12.5 D_alert + §12.6 permutation + §12.11 LOSO (window level)
# ──────────────────────────────────────────────────────────────────────


def collect_windows(store: dict, mode: str, fps: float, nperseg: int):
    """Per-window reliable-band vectors, LF power, subject and state labels."""
    segs = segments_for_mode(store, mode)
    vecs, lfs, subjects, states = [], [], [], []
    for (subj, state), sig in segs.items():
        freqs, psds, _ = ff.welch_window_psds(sig, fps, nperseg=nperseg, noverlap=0.5)
        if psds.shape[0] == 0:
            continue
        v = ff.reliable_band_vector(freqs, psds)
        lf = ff.window_band_series(freqs, psds, bands=("LF",))["LF"]
        for i in range(psds.shape[0]):
            vecs.append(v[i]); lfs.append(lf[i]); subjects.append(subj); states.append(state)
    if not vecs:
        return None
    return (np.asarray(vecs), np.asarray(lfs), np.asarray(subjects), np.asarray(states))


def d_alert_for_k(high_z, low_z, subj_high, subj_low, k, seed):
    centers = ff.d_alert_library(high_z, k=k, seed=seed)
    d_high = ff.d_alert_distances(high_z, centers)
    d_low = ff.d_alert_distances(low_z, centers)
    subjects = sorted(set(subj_high.tolist()) & set(subj_low.tolist()))
    high_med = {s: float(np.median(d_high[subj_high == s])) for s in subjects}
    low_med = {s: float(np.median(d_low[subj_low == s])) for s in subjects}
    summ = paired_delta_summary(high_med, low_med, f"D_alert_K{k}", seed=seed)
    return high_med, low_med, summ


def d_alert_loo(high_z, low_z, subj_high, subj_low, k, seed):
    subjects = sorted(set(subj_high.tolist()) & set(subj_low.tolist()))
    diffs = []
    for s in subjects:
        lib = np.where(subj_high != s)[0]
        if lib.size < k:
            continue
        centers = ff.d_alert_library(high_z[lib], k=k, seed=seed)
        dh = ff.d_alert_distances(high_z[subj_high == s], centers)
        dl = ff.d_alert_distances(low_z[subj_low == s], centers)
        diffs.append(float(np.median(dl) - np.median(dh)))
    diffs = np.asarray(diffs)
    return {"n_subjects": int(diffs.size), "n_up": int((diffs > 0).sum()),
            "delta_median": float(np.median(diffs)) if diffs.size else float("nan")}


def group_permutation(lf_high_by_subj, lf_low_by_subj, n_perm, seed):
    """Group ΔLF = mean over subjects of (mean LF_low − mean LF_high); permute
    window labels within each subject (preserving per-condition counts)."""
    subjects = sorted(set(lf_high_by_subj) & set(lf_low_by_subj))
    subjects = [s for s in subjects if lf_high_by_subj[s].size >= 2 and lf_low_by_subj[s].size >= 2]
    if not subjects:
        return {"n_subjects": 0, "group_delta_obs": float("nan"), "p_one_tailed": float("nan")}
    obs_per = {s: lf_low_by_subj[s].mean() - lf_high_by_subj[s].mean() for s in subjects}
    group_obs = float(np.mean([obs_per[s] for s in subjects]))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm_means = []
        for s in subjects:
            pooled = np.concatenate([lf_high_by_subj[s], lf_low_by_subj[s]])
            n_hi = lf_high_by_subj[s].size
            perm = rng.permutation(pooled.size)
            ph, pl = pooled[perm[:n_hi]], pooled[perm[n_hi:]]
            perm_means.append(pl.mean() - ph.mean())
        if float(np.mean(perm_means)) <= group_obs:
            count += 1
    return {"n_subjects": len(subjects), "group_delta_obs": group_obs,
            "p_one_tailed": (1.0 + count) / (1.0 + n_perm)}


def loso_freq_svm(features, labels, subjects, seed):
    from sklearn.svm import SVC

    uniq = sorted(set(subjects.tolist()))
    yt, yp, fold_acc = [], [], []
    for s in uniq:
        te = subjects == s
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0:
            continue
        Xtr, Xte = features[tr], features[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit(Xtr, labels[tr])
        pred = clf.predict(Xte)
        yt.extend(labels[te].tolist()); yp.extend(pred.tolist())
        fold_acc.append(float((labels[te] == pred).mean()))
    yt, yp = np.asarray(yt), np.asarray(yp)
    return {"n_windows": int(yt.size), "n_folds": len(fold_acc),
            "accuracy": float((yt == yp).mean()) if yt.size else float("nan"),
            "fold_acc_mean": float(np.mean(fold_acc)) if fold_acc else float("nan"),
            "fold_acc_std": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else float("nan")}


# ──────────────────────────────────────────────────────────────────────
# Figures
# ──────────────────────────────────────────────────────────────────────


def fig_group_psd(store, mode, fps, nperseg, stem):
    import matplotlib.pyplot as plt

    segs = segments_for_mode(store, mode)
    psd_h, psd_l, freqs = [], [], None
    for (subj, state), sig in segs.items():
        f, p = ff.welch_segment_psd(sig, fps, nperseg=nperseg)
        freqs = f
        (psd_h if state == ff.ALERT else psd_l).append(p)
    if not psd_h or not psd_l or freqs is None:
        return None
    mh, ml = np.mean(psd_h, 0), np.mean(psd_l, 0)
    sh = np.std(psd_h, 0) / np.sqrt(len(psd_h))
    sl = np.std(psd_l, 0) / np.sqrt(len(psd_l))
    fig, ax = plt.subplots(figsize=(7.08, 3.2))
    ax.plot(freqs, mh, color=ALERT_COLOR, lw=1.2, label="High focus (mean)")
    ax.fill_between(freqs, mh - sh, mh + sh, color=ALERT_COLOR, alpha=0.18)
    ax.plot(freqs, ml, color=FATIGUE_COLOR, lw=1.2, label="Low focus (mean)")
    ax.fill_between(freqs, ml - sl, ml + sl, color=FATIGUE_COLOR, alpha=0.18)
    ax.axvspan(0.1, 0.5, color="#BDE3F0", alpha=0.5, zorder=0)
    ax.axvspan(0.5, 2.0, color="#F6E7B4", alpha=0.5, zorder=0)
    ax.set_xlim(0, min(5.0, freqs[-1]))
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Absolute PSD (px$^2$/Hz)")
    ax.legend(fontsize=6.5)
    ax.set_title(f"{mode}, Welch nperseg={nperseg} (LF shaded blue, MF shaded yellow)", fontsize=7)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf")); fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    return stem


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    set_nature_rc()
    # The primary window must be among the robustness choices, otherwise the
    # H2'' verdict (which reads the primary window's band tests) finds nothing.
    if args.nperseg_main not in args.nperseg_choices:
        args.nperseg_choices = sorted(set(args.nperseg_choices) | {args.nperseg_main})
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)

    store = load_frame_store(Path(args.results_dir))
    subjects = sorted({s for (s, t, st) in store})
    print(f"Segments: {len(store)} | subjects: {len(subjects)} | fps: {args.fps}")
    print(f"Welch primary window: {args.nperseg_main} samples = {args.nperseg_main/args.fps:.2f} s "
          f"| robustness choices: {args.nperseg_choices}")

    # ---- §12.4 absolute band power ----
    band_df = segment_band_table(store, args.fps, args.nperseg_choices)
    band_df.to_csv(out / "band_abs_power.csv", index=False, float_format="%.6g")
    tests = pd.DataFrame(paired_band_tests(band_df, args.task_modes, args.nperseg_choices, args.seed))
    tests.to_csv(out / "band_tests.csv", index=False, float_format="%.6g")
    verdict = freq_redistribution_verdict(tests, args.nperseg_main, args.alpha)
    print("\n[§12.4 frequency redistribution H2'']")
    for _, r in tests[(tests.nperseg == args.nperseg_main) & (tests.task_mode == "all")].iterrows():
        print(f"  {r['band']:>5s}: high {r['high_median']:.3g} -> low {r['low_median']:.3g} "
              f"| ↑{int(r['n_up'])} ↓{int(r['n_down'])} | p2={r['p_two_sided']:.2e} | dz={r['cohen_dz']:.2f}")
    print(f"  verdict: {verdict.get('verdict')}")

    # ---- §12.5 D_alert + §12.6 permutation + §12.11 LOSO (window level) ----
    d_summary, k_sens, k_sel, perm_rows, loso_rows = None, [], [], [], []
    per_subject_rows = []
    for mode in args.task_modes:
        pack = collect_windows(store, mode, args.fps, args.nperseg_main)
        if pack is None:
            print(f"\n[mode {mode}] no Welch windows (segment shorter than nperseg) — skipped")
            continue
        vecs, lfs, subj_arr, state_arr = pack
        high_m = state_arr == ff.ALERT
        low_m = state_arr == ff.FATIGUE
        high_z = ff.standardize_with_reference(vecs[high_m], vecs[high_m])
        low_z = ff.standardize_with_reference(vecs[low_m], vecs[high_m])
        subj_high, subj_low = subj_arr[high_m], subj_arr[low_m]
        print(f"\n[mode {mode}] windows: high {high_m.sum()}, low {low_m.sum()}, "
              f"vector dim {vecs.shape[1]}")

        # K selection (inertia + silhouette) on all windows
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        all_z = np.concatenate([high_z, low_z], axis=0)
        k_lo, k_hi = args.k_range
        for k in range(k_lo, k_hi + 1):
            if all_z.shape[0] <= k:
                continue
            km = KMeans(n_clusters=k, random_state=args.seed, n_init=10).fit(all_z)
            sil = silhouette_score(all_z, km.labels_, sample_size=min(4000, all_z.shape[0]), random_state=args.seed)
            k_sel.append({"task_mode": mode, "K": k, "inertia": float(km.inertia_), "silhouette": float(sil)})

        # K sensitivity for D_alert
        common = sorted(set(subj_high.tolist()) & set(subj_low.tolist()))
        for k in range(k_lo, k_hi + 1):
            if high_z.shape[0] <= k:
                continue
            hm, lm, summ = d_alert_for_k(high_z, low_z, subj_high, subj_low, k, args.seed)
            summ.update({"task_mode": mode, "K": k, "is_primary": k == args.k_default})
            k_sens.append(summ)
            if k == args.k_default:
                d_summary = summ
                loo = d_alert_loo(high_z, low_z, subj_high, subj_low, k, args.seed)
                for s in common:
                    per_subject_rows.append({"task_mode": mode, "subject_id": s,
                                             "d_alert_high_median": hm.get(s, np.nan),
                                             "d_alert_low_median": lm.get(s, np.nan),
                                             "d_alert_delta": lm.get(s, np.nan) - hm.get(s, np.nan)})
                print(f"  [D_alert K={k}] high {summ['alert_median_of_medians']:.3f} -> "
                      f"low {summ['fatigue_median_of_medians']:.3f} | p={summ['p_wilcoxon_two_sided']:.2e} "
                      f"dz={summ['cohen_dz']:.2f} | ↑{summ['n_up']}/{summ['n_subjects']} "
                      f"| LOO ↑{loo['n_up']}/{loo['n_subjects']}")

        # ---- §12.6 permutation on per-window LF ----
        lf_high_by, lf_low_by = {}, {}
        for s in common:
            lh = lfs[high_m & (subj_arr == s)]
            ll = lfs[low_m & (subj_arr == s)]
            if lh.size >= 2 and ll.size >= 2:
                lf_high_by[s], lf_low_by[s] = lh, ll
        for s in sorted(lf_high_by):
            res = ff.permutation_delta_lf(lf_high_by[s], lf_low_by[s], n_perm=args.n_perm,
                                          seed=args.seed + (hash(s) % 10000))
            res.update({"task_mode": mode, "subject_id": s})
            perm_rows.append(res)
        gperm = group_permutation(lf_high_by, lf_low_by, args.n_perm, args.seed)
        gperm.update({"task_mode": mode, "subject_id": "GROUP"})
        perm_rows.append(gperm)
        n_sig = sum(1 for r in perm_rows if r["task_mode"] == mode and r["subject_id"] != "GROUP"
                    and np.isfinite(r.get("p_one_tailed", np.nan)) and r["p_one_tailed"] < args.alpha)
        print(f"  [permutation] subjects p<{args.alpha}: {n_sig}/{len(lf_high_by)} "
              f"| group ΔLF={gperm['group_delta_obs']:.3g}, p={gperm['p_one_tailed']:.4f}")

        # ---- §12.11 LOSO on the window frequency vector ----
        feats = np.concatenate([high_z, low_z], axis=0)
        labels = np.concatenate([np.zeros(high_z.shape[0], int), np.ones(low_z.shape[0], int)])
        subj_lab = np.concatenate([subj_high, subj_low])
        if feats.shape[1] > 0 and len(set(subj_lab.tolist())) >= 3:
            loso = loso_freq_svm(feats, labels, subj_lab, args.seed)
            loso.update({"task_mode": mode, "feature": "reliable_band_vector_0p1_2Hz"})
            loso_rows.append(loso)
            print(f"  [LOSO freq] acc={loso['accuracy']*100:.1f}% "
                  f"(±{loso['fold_acc_std']*100:.1f}%, {loso['n_folds']} folds, n={loso['n_windows']})")

        if not args.skip_figures and mode == "all":
            try:
                fig_group_psd(store, mode, args.fps, args.nperseg_main, fig_dir / "fig_freq_group_psd_all")
            except Exception as exc:
                print(f"  [fig warn] {exc}")

    # ---- write outputs ----
    if k_sel:
        pd.DataFrame(k_sel).to_csv(out / "d_alert_k_selection.csv", index=False, float_format="%.6g")
    if k_sens:
        pd.DataFrame(k_sens).to_csv(out / "d_alert_k_sensitivity.csv", index=False, float_format="%.6g")
    if d_summary is not None:
        pd.DataFrame([d_summary]).to_csv(out / "d_alert_subject_summary.csv", index=False, float_format="%.6g")
    if per_subject_rows:
        pd.DataFrame(per_subject_rows).to_csv(out / "d_alert_per_subject.csv", index=False, float_format="%.6f")
    if perm_rows:
        pd.DataFrame(perm_rows).to_csv(out / "permutation_dLF.csv", index=False, float_format="%.6g")
    if loso_rows:
        pd.DataFrame(loso_rows).to_csv(out / "loso_freq_features.csv", index=False, float_format="%.6g")

    summary = {
        "config": {k: v for k, v in vars(args).items()},
        "n_segments": len(store),
        "n_subjects": len(subjects),
        "freq_redistribution_verdict": verdict,
        "d_alert_primary": d_summary,
        "bands_note": "ULF<0.1, LF 0.1-0.5, MF 0.5-2, TOTAL=abs 0.1-2Hz, NOISE 2-15Hz (report only)",
    }
    (out / "freq_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")
    print("论文定位：§12.4 频域重分配（绝对功率）+ §12.5 D_alert（K 无关）+ §12.6 置换 + §12.11 频域 LOSO。")


if __name__ == "__main__":
    main()
