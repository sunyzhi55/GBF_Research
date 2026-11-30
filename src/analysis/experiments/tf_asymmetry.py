"""P0 sensitivity: does the σ state effect depend on the TF-calibration asymmetry?

Frozen preprocessing applies the TF calibration network to ALERT only (sleepy
pass-through) — a state-dependent processing gain that could inflate Δσ. This
script compares the σ/IQR state effect on two gamma tables:

  * after  = frozen main extraction (deviation_px_after_calibrate; TF on alert)
  * before = re-extraction with --deviation-field deviation_px_before_calibrate
             (both states on the SAME geometric chain, no TF)

If the effect survives on the before table (direction + significance), the core
claim does not depend on the TF asymmetry. Main results stay frozen; this is a
sensitivity analysis only. Missing-field frames were skipped and counted at
extraction time (no silent fallback to the after field).

Remote one-click (opt-in, heavy re-extraction):
    python scripts/extract_gamma_params.py --data-root <JSONL_ROOT> \
        --deviation-field deviation_px_before_calibrate
    python scripts/gbf.py tf \
        --before-gamma-table outputs/core_experiment/extraction_before_calibrate/gamma_params_table.csv

Outputs: per_subject.csv, summary.json (before/after deltas + verdict)
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st
from analysis.subjects import load_included  # noqa: E402
from analysis import paths as P  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TF-asymmetry sensitivity (before vs after calibrate)")
    p.add_argument("--before-gamma-table", type=str, required=True,
                   help="pre-TF gamma table (extraction/before_gamma_params_table.csv)")
    p.add_argument("--after-gamma-table", type=str,
                   default=str(P.extraction_path("main", "gamma_params_table.csv")),
                   help="frozen (post-TF) gamma table")
    p.add_argument("--include-subjects", type=str,
                   default=f"{P.out('gate')}/included_subjects.csv")
    p.add_argument("--output-dir", type=str, default=P.out("sensitivity"))
    p.add_argument("--before-loso", type=str, default=None,
                   help="feature_ablation_loso.csv on the before-calibrate chain")
    p.add_argument("--after-loso", type=str, default=None,
                   help="feature_ablation_loso.csv on the frozen after-calibrate chain")
    return p.parse_args()


def _time_macro(loso_csv: str | None) -> float:
    """Subject-level macro accuracy of the 'time' subset (mode=all) from an ablation table."""
    if not loso_csv or not Path(loso_csv).exists():
        return float("nan")
    d = pd.read_csv(loso_csv)
    row = d[(d["mode"] == "all") & (d["subset"] == "time")]
    return float(row.iloc[0]["subj_macro_acc"]) if len(row) else float("nan")


def _keep_set(include_csv: str | None) -> set[str] | None:
    """n=19 gate: keep rows of the ``all`` condition marked included."""
    return load_included(include_csv, condition="all")


def state_effect(table_csv: str, keep: set[str] | None) -> dict:
    """Per-subject σ median state effect (low − alert) from a gamma table."""
    d = pd.read_csv(table_csv, dtype={"subject_id": str})
    d["subject_id"] = d["subject_id"].str.zfill(2)
    if keep is not None:
        d = d[d["subject_id"].isin(keep)]
    states = sorted(d["state"].unique())
    low = "sleepy" if "sleepy" in states else [s for s in states if s != "alert"][0]
    med = d.pivot_table(index="subject_id", columns="state", values="std_dev", aggfunc="median")
    delta = (med[low] - med["alert"]).dropna()
    n_pos = int((delta > 0).sum())
    try:
        p = float(st.wilcoxon(delta, alternative="greater").pvalue)
    except ValueError:
        p = float("nan")
    dz = float(delta.mean() / delta.std(ddof=1)) if delta.std(ddof=1) > 0 else float("nan")
    return {"low_state": low,
            "sigma_median_alert_px": float(med["alert"].median()),
            "sigma_median_low_px": float(med[low].median()),
            "delta_sigma_median_px": float(delta.median()),
            "delta_sigma_mean_px": float(delta.mean()),
            "n_positive": n_pos, "n_subjects": int(len(delta)),
            "wilcoxon_p_one_sided": p, "dz": dz,
            "per_subject_delta": {str(k): float(v) for k, v in delta.items()}}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    args = parse_args()
    keep = _keep_set(args.include_subjects)
    before = state_effect(args.before_gamma_table, keep)
    after = state_effect(args.after_gamma_table, keep) if Path(args.after_gamma_table).exists() else None

    survived = (before["n_positive"] >= before["n_subjects"] - 1
                and before["wilcoxon_p_one_sided"] < 0.05)
    verdict = ("状态效应在无 TF 不对称的同一几何链上保持（方向与显著性一致）→ 核心效应不依赖 TF 校准不对称"
               if survived else
               "状态效应在 before-calibrate 链上减弱/消失 → 须如实降级表述并讨论 TF 不对称贡献")

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, v in before["per_subject_delta"].items():
        rows.append({"subject_id": s, "delta_sigma_before_px": v,
                     "delta_sigma_after_px": (after or {}).get("per_subject_delta", {}).get(s, float("nan"))})
    pd.DataFrame(rows).to_csv(out / "tf_asymmetry_per_subject.csv", index=False)

    before_loso = _time_macro(args.before_loso)
    after_loso = _time_macro(args.after_loso)
    tf_effect = {
        "alert_sigma_reduction_px": (before["sigma_median_alert_px"] - after["sigma_median_alert_px"])
        if after else float("nan"),
        "fatigue_sigma_identical": bool(after and abs(before["sigma_median_low_px"] - after["sigma_median_low_px"]) < 1e-6),
        "loso_time_macro_before": before_loso,
        "loso_time_macro_after": after_loso,
        "loso_gain_pp": (after_loso - before_loso) * 100 if np.isfinite(before_loso) and np.isfinite(after_loso) else float("nan"),
    }
    summary = {"experiment": "tf_asymmetry_sensitivity",
               "before_calibrate": {k: v for k, v in before.items() if k != "per_subject_delta"},
               "after_calibrate_frozen": {k: v for k, v in (after or {}).items() if k != "per_subject_delta"},
               "effect_survives_without_tf_asymmetry": bool(survived),
               "tf_calibration_effect": tf_effect,
               "verdict": verdict,
               "note": "主结果冻结不动；本分析仅为敏感性加固。before 表由 extract_gamma_params "
                       "--deviation-field deviation_px_before_calibrate 重抽取（缺字段帧跳过计数、禁止静默回退）。"
                       "tf_calibration_effect 量化 TF 校准的作用：alert σ 压缩量、fatigue σ 是否不变（直通验证）、"
                       "以及跨被试判别力增益（after LOSO − before LOSO）。"}
    (out / "tf_asymmetry_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    print(f"before: Δσ median = {before['delta_sigma_median_px']:.1f} px, "
          f"{before['n_positive']}/{before['n_subjects']} 同向, p = {before['wilcoxon_p_one_sided']:.2g}")
    print(verdict)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
