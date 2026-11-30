"""Three-channel comparison: LOSO / direction / compactness (MMD + SR moved out).

This module is what remains of the former ``channel_comparison`` experiment after
the 2026-11-28 consolidation:

* the **separability** battery moved to ``experiments/separability.py`` (it is the
  same 2-D ellipse machinery, now with every convention in one table);
* the **MMD** battery moved to ``experiments/mmd.py`` (same estimator, one table
  with a ``channel`` column).

What is still unique here is the *matched-grid* discriminability / direction /
compactness view of the three channels, which no other experiment produces.
Everything is written into ``outputs/discriminability/`` because these are LOSO
and feature-geometry numbers, not a separate result family.

Channels (zero code coupling with upstream)
-------------------------------------------
  gbf     rebuilt from frame_deviations.npz via the frozen ``extract_operator``
  facial  re-extracted from JSONL per grid + pooled PCA(2)      (needs --data-root)
  eye     upstream ``eye_window_features_w{W}_s{S}.csv``        (needs --eye-metrics-dir)

Feature-set naming: the old tables called the GBF set ``all`` although it is the
4-D time-domain set — which collided with the 13-D ``all`` of the ablation table.
Here it is ``gbf_time`` / ``facial_pc12`` / ``eye_all4``; the legacy label is kept
in ``feature_set_raw`` so old queries and documents remain traceable.

Outputs (inside ``outputs/discriminability/``)
---------------------------------------------
    channels_discriminability.csv   LOSO macro acc/AUC + CI, n19 and n20
    channels_direction.csv          per-feature Δ direction consistency
    channels_compactness.csv        Fisher / silhouette / LOSO-centroid
    channels_summary.json           eye verdict, reliability flags, circularity note
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import channel_metrics as cm  # noqa: E402
from analysis import focus_eval as fe  # noqa: E402
from analysis import paths as P  # noqa: E402
from analysis.subjects import load_included  # noqa: E402

CIRCULARITY = ("n=19 由眼部指标并集门槛选出，eye 的 H1 方向一致性部分由选择保证；"
               "证据重心在 LOSO 与 SR（从未参与选择）。n=20 敏感性另报。")

#: channel -> {new feature-set name: legacy label}
FEATURE_SETS: dict[str, dict[str, str]] = {
    "gbf": {"gbf_time": "all"},
    "facial": {"facial_pc12": "all"},
    "eye": {"mean_occ": "mean_occ", "perclos_50": "perclos_50",
            "blink_rate_ge100ms_per_min": "blink_rate_ge100ms_per_min",
            "closure_dur_per_min_ge500ms_s": "closure_dur_per_min_ge500ms_s",
            "eye_all4": "all4"},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Three-channel LOSO / direction / compactness comparison")
    p.add_argument("--results-dir", type=str, default=P.out("extraction"),
                   help="dir holding main_frame_deviations.npz (GBF features per grid)")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--eye-metrics-dir", type=str, default=None)
    p.add_argument("--include-subjects", type=str,
                   default=f"{P.out('gate')}/included_subjects.csv")
    p.add_argument("--grids", type=str, default="256:128,128:64,512:256")
    p.add_argument("--channels", type=str, default="gbf,facial,eye")
    p.add_argument("--batteries", type=str, default="discriminability,direction,compactness")
    p.add_argument("--output-dir", type=str, default=P.out("discriminability"))
    p.add_argument("--landmark-dim", type=int, default=70)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def parse_grids(s: str) -> list[tuple[int, int]]:
    return [tuple(int(x) for x in part.strip().split(":")) for part in s.split(",")]


def _keep_set(include_csv: str | None) -> set[str] | None:
    """n=19 gate: keep rows of the ``all`` condition marked included."""
    return load_included(include_csv, condition="all")


def build_gbf(frame_store: dict, window: int, stride: int) -> pd.DataFrame:
    return fe.rebuild_time_features(frame_store, window, stride)


def build_facial(data_root: Path, window: int, stride: int, landmark_dim: int, seed: int) -> pd.DataFrame:
    """Facial pc1/pc2 per grid; PCA fitted on ALL subjects (matches the historical battery)."""
    from sklearn.decomposition import PCA

    from analysis.gamma_window import extract_facial_window_features
    from data.io import discover_sequences, iter_jsonl

    blocks, rows = [], []
    for seq in discover_sequences(data_root):
        if not seq.path.exists():
            continue
        records = list(iter_jsonl(seq.path))
        feats = extract_facial_window_features(records, window_size=window,
                                               stride=stride, landmark_dim=landmark_dim)
        if feats.shape[0] == 0:
            continue
        blocks.append(feats)
        state = "alert" if seq.label == 0 else "fatigue"
        for start in range(0, len(records) - window + 1, stride):
            rows.append({"subject_id": seq.subject_id, "task_type": seq.task_type,
                         "state": state, "window_start": start})
    if not blocks:
        return pd.DataFrame()
    proj = PCA(n_components=2, random_state=seed).fit_transform(
        np.concatenate(blocks, axis=0).astype(np.float64))
    df = pd.DataFrame(rows)
    df["pc1"], df["pc2"] = proj[:, 0], proj[:, 1]
    return df


def build_eye(eye_dir: Path, window: int, stride: int) -> pd.DataFrame:
    csv = eye_dir / f"eye_window_features_w{window}_s{stride}.csv"
    if not csv.exists() and (window, stride) == (256, 128):
        csv = eye_dir / "eye_window_features.csv"
    if not csv.exists():
        return pd.DataFrame()
    return pd.read_csv(csv, dtype={"subject_id": str})


def feature_sets(channel: str) -> dict[str, list[str]]:
    cols, _ = cm.CHANNELS[channel]
    if channel == "eye":
        sets = {c: [c] for c in cols}
        sets["eye_all4"] = cols
        return sets
    return {next(iter(FEATURE_SETS[channel])): cols}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    keep = _keep_set(args.include_subjects)
    grids = parse_grids(args.grids)
    channels = [c.strip() for c in args.channels.split(",")]
    batteries = set(b.strip() for b in args.batteries.split(","))

    npz = P.extraction_file(args.results_dir, "main", "frame_deviations.npz")
    frame_store = None
    if npz.exists():
        with np.load(npz) as z:
            frame_store = {k: z[k] for k in z.files}
    else:
        print(f"  [warn] {npz.name} missing -> gbf channel skipped")

    disc_rows, dir_rows, comp_rows, skipped = [], [], [], []
    for window, stride in grids:
        overlap = stride < window
        for channel in channels:
            if channel == "gbf":
                raw = build_gbf(frame_store, window, stride) if frame_store else pd.DataFrame()
            elif channel == "facial":
                raw = build_facial(Path(args.data_root), window, stride,
                                   args.landmark_dim, args.seed) if args.data_root else pd.DataFrame()
            elif channel == "eye":
                raw = build_eye(Path(args.eye_metrics_dir), window, stride) if args.eye_metrics_dir else pd.DataFrame()
            else:
                continue
            cols, _pair = cm.CHANNELS[channel]
            if raw is None or len(raw) == 0 or not set(cols).issubset(raw.columns):
                skipped.append({"window": window, "stride": stride, "channel": channel})
                continue
            d = cm.prepare(raw, cols, keep)
            if len(d) == 0:
                skipped.append({"window": window, "stride": stride, "channel": channel})
                continue
            base = {"window": window, "stride": stride, "overlap": overlap, "channel": channel}

            if "direction" in batteries:
                for feat, rec in cm.direction_battery(d, cols).items():
                    dir_rows.append({**base, "feature": feat, **rec})
            for fs_name, fs_cols in feature_sets(channel).items():
                dd = cm.prepare(raw, fs_cols, keep)
                raw_label = FEATURE_SETS[channel][fs_name]
                if "discriminability" in batteries:
                    for sample, kk in [("n19", keep), ("n20", None)]:
                        block = cm.loso_battery(cm.prepare(raw, fs_cols, kk), fs_cols,
                                                seed=args.seed, n_boot=args.n_boot)
                        if block:
                            disc_rows.append({**base, "sample": sample, "feature_set": fs_name,
                                              "feature_set_raw": raw_label, **block})
                if "compactness" in batteries:
                    block = cm.compactness_battery(dd, fs_cols, seed=args.seed)
                    if block:
                        comp_rows.append({**base, "feature_set": fs_name,
                                          "feature_set_raw": raw_label, **block})
            print(f"[{window}/{stride}] {channel:6s} done "
                  f"({len(d)} windows, {d['subject_id'].nunique()} subjects)", flush=True)

    for name, rows in (("channels_discriminability", disc_rows),
                       ("channels_direction", dir_rows),
                       ("channels_compactness", comp_rows)):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)

    # ---- eye verdict (LOSO-based) + reliability flags ---------------------
    eye_disc = next((r for r in disc_rows if r["channel"] == "eye"
                     and r["feature_set"] == "eye_all4" and r["sample"] == "n19"), {})
    gbf_disc = next((r for r in disc_rows if r["channel"] == "gbf"
                     and r["feature_set"] == "gbf_time" and r["sample"] == "n19"), {})
    eye_lo = eye_disc.get("macro_ci_low", float("nan"))
    gbf_mu = gbf_disc.get("macro_acc", float("nan"))
    passed = bool(np.isfinite(eye_lo) and eye_lo > gbf_mu)
    verdict = ("eye 跨个体判据达到/超过 GBF → 降调为'部分信息共享'，诚实报告" if passed else
               f"最强面部状态特征亦不具备免校准跨个体统一模式"
               f"（eye all4 LOSO 宏平均 {eye_disc.get('macro_acc', float('nan'))*100:.1f}% "
               f"vs GBF {gbf_mu*100:.1f}%）→ 通道特异性成立")
    reliability = {}
    for r in dir_rows:
        if r["channel"] == "eye":
            reliability[r["feature"]] = {
                "n_positive": r["n_positive"], "n_subjects": r["n_subjects"],
                "zero_delta_frac": r["zero_delta_frac"],
                "flag": ("sparse" if r["zero_delta_frac"] > 0.3 or r["n_positive"] < 0.6 * r["n_subjects"]
                         else "ok")}
    summary = {"experiment": "channels",
               "grids": [{"window": w, "stride": s} for w, s in grids],
               "channels": channels, "batteries": sorted(batteries),
               "skipped": skipped, "seed": args.seed,
               "eye_circularity_statement": CIRCULARITY,
               "eye_contingency_verdict": verdict,
               "eye_feature_reliability": reliability,
               "gbf_reference": {"loso_time_macro": gbf_mu},
               "moved_out": {"separability": f"{P.out('separability')}/metrics.csv",
                             "mmd": f"{P.out('mmd')}/summary.csv"},
               "note": "三通道同一线性SVM/z-score口径；窗长越长LOSO越高对任何通道成立，"
                       "GBF 优势看同窗长通道间差。SR 与 MMD 已并入 separability/ 与 mmd/。"}
    (out / "channels_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(verdict)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
