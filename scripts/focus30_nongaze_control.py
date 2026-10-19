#!/usr/bin/env python
"""§12.9 Non-gaze video negative control (20260914 plan).

CHANNEL SPECIFICITY test: if the high/low-focus fingerprint were a generic
"looks tired" video effect rather than a GAZE-trajectory effect, a channel
that does NOT contain gaze would carry it too. The control must therefore be
built from a signal that is independent of the gaze estimate.

IMPORTANT (data clarification): in this dataset `pitch_yaw_rad` is the EYE
GAZE direction — i.e. the SAME channel the deviation/频率 features are derived
from. Using it here would leak the gaze signal into the "non-gaze" control and
make the specificity test circular. Head pose is NOT available as a separate
signal. So the negative control uses ONLY facial appearance:
`facial_landmark_35` (35 landmarks -> window mean+std -> pooled PCA PC1/PC2).
No pitch_yaw, no RetinaFace fallback, no other features.

Analyses, mirroring the gaze pipeline:
  1. Δ-framework direction consistency on each facial-appearance component
     (per-subject high- vs low-focus medians, paired Wilcoxon, n_up/n_down).
     Expected: consistency near random (< 60 %), especially for hard.
  2. RBF-SVM leave-one-subject-out classification of high vs low focus on the
     facial-appearance features. Expected: hard ≈ chance (50 %).
  3. easy PC1 (and every facial metric) p-values go through Bonferroni /
     FDR-BH multiple-comparison correction (§12.13; the plan singles out
     "非注视视频 easy PC1 必须校正").

Input  : --data-root (FatigueGuard JSONL tree, uses `facial_landmark_35`)
Outputs: <output-dir>/{nongaze_window_features.csv, nongaze_delta.csv,
         nongaze_loso.csv, nongaze_mc_correction.csv, nongaze_summary.json}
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

from analysis.fft_features import paired_delta_summary  # noqa: E402
from analysis.focus_stats import apply_correction  # noqa: E402
from analysis.gamma_window import sliding_window_starts  # noqa: E402
from data.io import discover_sequences, iter_jsonl, load_included_subjects, parse_points  # noqa: E402

# Facial-appearance components only (the non-gaze channel). NO head pose /
# pitch_yaw — that is the gaze channel itself (see module docstring).
FACIAL_METRICS = ["pc1", "pc2"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§12.9 non-gaze video negative control (facial_landmark_35 appearance only)")
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 main-analysis gate)")
    p.add_argument("--output-dir", type=str, default="outputs/focus30/nongaze")
    p.add_argument("--window-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--landmark-dim", type=int, default=70, help="flattened facial_landmark_35 dim (35 pts x 2)")
    p.add_argument("--task-modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--consistency-max", type=float, default=0.60, help="negative-control gate: consistency must stay below this")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def facial_landmark_frames(records: list[dict], landmark_dim: int = 70) -> np.ndarray:
    """Per-frame flattened `facial_landmark_35` -> [N, landmark_dim].

    Uses ONLY the facial_landmark_35 field (no RetinaFace fallback, no
    pitch_yaw): the negative control must be a pure facial-appearance channel.
    Missing frames are zero-filled; returns [N, 0] if the field is absent
    everywhere so the caller can disable the channel.
    """
    found = False
    for rec in records:
        if parse_points(rec.get("facial_landmark_35")):
            found = True
            break
    if not found:
        return np.zeros((len(records), 0), dtype=np.float32)
    use_dim = landmark_dim if landmark_dim else 70
    frames = np.zeros((len(records), use_dim), dtype=np.float32)
    for i, rec in enumerate(records):
        pts = parse_points(rec.get("facial_landmark_35"))
        if not pts:
            continue
        flat = np.asarray(pts, dtype=np.float32).flatten()[:use_dim]
        frames[i, : flat.size] = flat
    return frames


def window_features(records, window_size, stride, landmark_dim):
    """Per-window facial-appearance vector [window_mean, window_std]."""
    frames_lm = facial_landmark_frames(records, landmark_dim)
    starts = sliding_window_starts(len(records), window_size, stride)
    rows = []
    if frames_lm.shape[1] > 0:
        for st in starts:
            w = frames_lm[st : st + window_size]
            rows.append(np.concatenate([w.mean(axis=0), w.std(axis=0, ddof=0)]))
    lm_mat = np.stack(rows).astype(np.float64) if rows else np.zeros((len(starts), 0))
    return lm_mat, len(starts)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    root = Path(args.data_root)
    if not root.exists():
        raise SystemExit(f"data root does not exist: {root}")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    sequences = [s for s in discover_sequences(root) if s.path.exists()]
    if not sequences:
        raise SystemExit(f"no *.jsonl sequences found under {root}")
    ids = load_included_subjects(args.include_subjects)
    if args.include_subjects and ids is None:
        print(f"[warn] --include-subjects {args.include_subjects} unusable — using full sample")
    if ids is not None:
        before = len(sequences)
        sequences = [s for s in sequences if str(s.subject_id).zfill(2) in ids]
        print(f"Subject inclusion: {before} -> {len(sequences)} sequences (n={len(ids)} subjects)")

    # ---- pass 1: collect window facial-appearance features for pooled PCA ----
    meta_rows, lm_blocks = [], []
    for seq in sequences:
        records = list(iter_jsonl(seq.path))
        if len(records) < args.window_size:
            continue
        state = "alert" if seq.label == 0 else "fatigue"
        lm, n_win = window_features(records, args.window_size, args.stride, args.landmark_dim)
        if n_win == 0:
            continue
        for wi in range(n_win):
            meta_rows.append({"subject_id": seq.subject_id, "task_type": seq.task_type,
                              "state": state, "window_idx": wi, "seq_name": seq.path.name})
        if lm.shape[1] > 0:
            lm_blocks.append(lm)

    if not meta_rows:
        raise SystemExit("no windows extracted — check window/stride vs data length")
    meta = pd.DataFrame(meta_rows)

    # ---- facial PCA (pooled, unsupervised) ----
    feat = meta.copy()
    if lm_blocks:
        lm_all = np.concatenate(lm_blocks, axis=0)
        if lm_all.shape[0] == len(meta) and lm_all.shape[1] >= 2:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2, random_state=args.seed)
            proj = pca.fit_transform(lm_all)
            feat["pc1"] = proj[:, 0]; feat["pc2"] = proj[:, 1]
            print(f"Windows: {len(meta)} | facial PCA explained variance: "
                  f"{pca.explained_variance_ratio_.round(3).tolist()}")
        else:
            print(f"Windows: {len(meta)} | [warn] facial_landmark_35 dim mismatch — PCA skipped")
    else:
        print(f"Windows: {len(meta)} | [warn] no facial_landmark_35 found — control unavailable")

    feat.to_csv(out / "nongaze_window_features.csv", index=False, float_format="%.6g")

    available_metrics = [m for m in FACIAL_METRICS if m in feat.columns]
    if not available_metrics:
        raise SystemExit("no facial-appearance features could be extracted "
                         "(facial_landmark_35 absent?) — non-gaze control unavailable")

    # ---- Δ-framework direction consistency + RBF-SVM LOSO per task mode ----
    delta_rows, loso_rows = [], []
    for mode in args.task_modes:
        sub = feat if mode in ("all", "both") else feat[feat["task_type"] == mode]
        # direction consistency per metric
        for metric in available_metrics:
            d = sub.dropna(subset=[metric])
            subj = sorted({s for s in d["subject_id"]
                           if (d[(d.subject_id == s) & (d.state == "alert")][metric].size > 0)
                           and (d[(d.subject_id == s) & (d.state == "fatigue")][metric].size > 0)})
            if len(subj) < 3:
                continue
            high = {s: float(np.median(d[(d.subject_id == s) & (d.state == "alert")][metric])) for s in subj}
            low = {s: float(np.median(d[(d.subject_id == s) & (d.state == "fatigue")][metric])) for s in subj}
            summ = paired_delta_summary(high, low, metric, n_boot=2000, seed=args.seed)
            n = summ["n_subjects"]
            consistency = max(summ["n_up"], summ["n_down"]) / n if n else float("nan")
            gate = "PASS(expected-random)" if (np.isfinite(consistency) and consistency < args.consistency_max
                                              and summ["p_wilcoxon_two_sided"] > 0.05) else "CHECK"
            delta_rows.append({"task_mode": mode, "metric": metric, "n_subjects": n,
                               "high_median": summ["alert_median_of_medians"],
                               "low_median": summ["fatigue_median_of_medians"],
                               "n_up": summ["n_up"], "n_down": summ["n_down"],
                               "consistency": consistency,
                               "p_two_sided": summ["p_wilcoxon_two_sided"],
                               "cohen_dz": summ["cohen_dz"], "gate": gate})

        # RBF-SVM LOSO on the facial-appearance features
        from sklearn.svm import SVC
        X = sub[available_metrics].to_numpy(float)
        y = (sub["state"] == "fatigue").to_numpy(int)
        s = sub["subject_id"].to_numpy()
        keep = np.isfinite(X).all(axis=1)
        X, y, s = X[keep], y[keep], s[keep]
        yt, yp, fold_acc = [], [], []
        for subj in sorted(set(s.tolist())):
            te = s == subj; tr = ~te
            if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd < 1e-12, 1.0, sd)
            clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=args.seed)
            clf.fit((X[tr] - mu) / sd, y[tr])
            pred = clf.predict((X[te] - mu) / sd)
            yt.extend(y[te].tolist()); yp.extend(pred.tolist())
            fold_acc.append(float((y[te] == pred).mean()))
        yt, yp = np.asarray(yt), np.asarray(yp)
        acc = float((yt == yp).mean()) if yt.size else float("nan")
        loso_rows.append({"task_mode": mode, "n_features": len(available_metrics),
                          "n_windows": int(yt.size), "n_folds": len(fold_acc),
                          "accuracy": acc,
                          "fold_acc_mean": float(np.mean(fold_acc)) if fold_acc else float("nan"),
                          "fold_acc_std": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else float("nan")})
        print(f"\n[mode {mode}] RBF-SVM LOSO accuracy = {acc*100:.1f}% (chance 50%)")
        for r in delta_rows:
            if r["task_mode"] == mode:
                print(f"  {r['metric']:>5s}: consistency {r['consistency']*100:.0f}% "
                      f"(↑{r['n_up']} ↓{r['n_down']}) | p={r['p_two_sided']:.3g} | {r['gate']}")

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out / "nongaze_delta.csv", index=False, float_format="%.6g")
    pd.DataFrame(loso_rows).to_csv(out / "nongaze_loso.csv", index=False, float_format="%.6g")

    # ---- §12.13 multiple-comparison correction on the non-gaze p-values ----
    mc_rows = []
    for mode in args.task_modes:
        sub = delta_df[delta_df["task_mode"] == mode]
        if sub.empty:
            continue
        pvals = sub["p_two_sided"].to_numpy(float)
        for method in ("bonferroni", "fdr_bh"):
            adj = apply_correction(pvals, method)
            for (_, r), a in zip(sub.iterrows(), adj):
                mc_rows.append({"task_mode": mode, "metric": r["metric"], "p_raw": r["p_two_sided"],
                                "method": method, "p_corrected": a,
                                "significant_after": bool(np.isfinite(a) and a < 0.05)})
    if mc_rows:
        pd.DataFrame(mc_rows).to_csv(out / "nongaze_mc_correction.csv", index=False, float_format="%.6g")

    summary = {
        "config": vars(args),
        "channel": "facial_landmark_35 appearance only (NO pitch_yaw / head pose — that is the gaze channel)",
        "available_metrics": available_metrics,
        "n_windows": int(len(meta)),
        "delta": delta_rows,
        "loso": loso_rows,
        "note": ("非注视视频阴性对照（§12.9）：仅用 facial_landmark_35 面部外观（PCA PC1/PC2）。"
                 "pitch_yaw_rad 是眼睛注视方向、与注视特征同源，若用于本对照会造成通道泄漏、"
                 "使特异性检验循环论证，故不使用；数据中亦无独立头姿信号。"
                 "预期 hard 接近随机、方向一致率 <60%；easy PC1 等 p 值已 Bonferroni/FDR 校正，"
                 "校正后不显著仅报告弱趋势。同等模式出现则通道特异性不成立。"),
    }
    (out / "nongaze_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
