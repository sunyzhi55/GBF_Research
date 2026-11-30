"""§12.10 identity-confound control + §12.13 multiple-comparison consolidation.

§12.10 身份混淆控制 (the plan demotes DANN/GRL from main evidence to a
confound-control report; identity is handled by the within-subject design,
random-intercept mixed models, LOSO and the non-gaze control):
  * random-intercept mixed model  metric ~ Condition + (1|Subject)  on the
    window-level σ / IQR / θ (statsmodels MixedLM, with a within-subject
    fixed-effect fallback so it always runs);
  * intake the DANN ID-Acc baseline from train_dann_decoupling.py output if
    present (REPORT ONLY — "身份混淆受控，不声称身份高度解耦").

§12.13 多重比较校正 — one consolidated table across families:
  * time-domain σ/IQR/θ           -> Bonferroni (α = 0.05/3 = 0.0167)
  * frequency main bands LF/MF/TOTAL -> Bonferroni (read from band_tests.csv)
  * mixed-model Condition effects (<=4 fixed effects) -> Sidak
  * everything                    -> FDR-BH (exploratory)

Inputs : --results-dir/gamma_params_table.csv
         --focus-dir/frequency/band_tests.csv      (optional)
         --dann-dir/dann_results.csv               (optional)
Outputs: <output-dir>/{mixed_models.csv, time_domain_paired.csv,
         id_acc_intake.csv, multiple_comparisons.csv, identity_summary.json}
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from analysis.focus_stats import apply_correction, mixedlm_condition_effect  # noqa: E402
from data.io import load_included_subjects  # noqa: E402
from analysis import paths as P  # noqa: E402

ALERT, FATIGUE = "alert", "fatigue"
TIME_METRICS = {"sigma": "std_dev", "iqr": "iqr", "theta": "theta_hat"}
EXPECTED = {"sigma": "increase", "iqr": "increase", "theta": "increase"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="§12.10 identity-confound mixed models + §12.13 multiple comparisons")
    p.add_argument("--results-dir", type=str, default=P.out("extraction"))
    p.add_argument("--focus-dir", type=str, default=None,
                   help="dir holding frequency/band_tests.csv (demoted analysis; optional)")
    p.add_argument("--dann-dir", type=str, default=None, help="dir with dann_results.csv (optional)")
    p.add_argument("--output-dir", type=str, default=P.out("boundary"))
    p.add_argument("--include-subjects", type=str, default=None,
                   help="included_subjects.csv (n=19 main-analysis gate)")
    p.add_argument("--task-modes", type=str, nargs="*", default=["all", "easy", "hard"])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def paired_time_domain(gamma: pd.DataFrame, mode: str, col: str, expected: str, seed: int) -> dict:
    sub = gamma if mode in ("all", "both") else gamma[gamma["task_type"] == mode]
    sub = sub.dropna(subset=[col])
    subj = sorted(sub["subject_id"].unique())
    hi, lo = [], []
    keep = []
    for s in subj:
        g = sub[sub["subject_id"] == s]
        a = g[g["state"] == ALERT][col].to_numpy(float)
        f = g[g["state"] == FATIGUE][col].to_numpy(float)
        if a.size >= 2 and f.size >= 2:
            hi.append(np.median(a)); lo.append(np.median(f)); keep.append(s)
    hi = np.asarray(hi); lo = np.asarray(lo)
    if hi.size < 3:
        return {"task_mode": mode, "metric": col, "n_subjects": int(hi.size),
                "p_two_sided": np.nan, "p_expected": np.nan, "dz": np.nan,
                "n_consistent": 0, "consistency": np.nan}
    diff = lo - hi
    try:
        _, p_two = sps.wilcoxon(lo, hi, alternative="two-sided")
    except ValueError:
        p_two = 1.0
    alt = "greater" if expected == "increase" else ("less" if expected == "decrease" else "two-sided")
    try:
        _, p_exp = sps.wilcoxon(lo, hi, alternative=alt)
    except ValueError:
        p_exp = 1.0
    sd = diff.std(ddof=1)
    dz = float(diff.mean() / sd) if sd > 0 else np.nan
    n_con = int((diff > 0).sum()) if expected == "increase" else int((diff < 0).sum())
    return {"task_mode": mode, "metric": col, "n_subjects": int(hi.size),
            "high_median": float(np.median(hi)), "low_median": float(np.median(lo)),
            "p_two_sided": float(p_two), "p_expected": float(p_exp), "dz": dz,
            "n_consistent": n_con, "consistency": float(n_con / hi.size)}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    gpath = P.extraction_file(args.results_dir, "main", "gamma_params_table.csv")
    if not gpath.exists():
        raise SystemExit(f"missing {gpath}; run extract_gamma_params.py first")
    gamma = pd.read_csv(gpath, dtype={"subject_id": str})
    ids = load_included_subjects(args.include_subjects)
    if args.include_subjects and ids is None:
        print(f"[warn] --include-subjects {args.include_subjects} unusable — using full sample")
    if ids is not None:
        before = gamma["subject_id"].nunique()
        gamma = gamma[gamma["subject_id"].astype(str).str.zfill(2).isin(ids)]
        print(f"Subject inclusion: {before} -> {gamma['subject_id'].nunique()} subjects (n=19 gate)")

    # ---- §12.10 time-domain paired tests + mixed models ----
    paired_rows, mixed_rows = [], []
    for mode in args.task_modes:
        sub = gamma if mode in ("all", "both") else gamma[gamma["task_type"] == mode]
        for label, col in TIME_METRICS.items():
            if col not in gamma.columns:
                continue
            pr = paired_time_domain(gamma, mode, col, EXPECTED[label], args.seed)
            pr["metric_label"] = label
            paired_rows.append(pr)
            # window-level mixed model: metric ~ Condition + (1|Subject)
            d = sub.dropna(subset=[col]).copy()
            if d.empty:
                continue
            d = d.rename(columns={col: "_y"})
            d["condition"] = (d["state"] == FATIGUE).astype(float)
            mm = mixedlm_condition_effect(d[["_y", "condition", "subject_id"]], "_y", "condition", "subject_id")
            mm.update({"task_mode": mode, "metric": col, "metric_label": label})
            mixed_rows.append(mm)
        print(f"[mode {mode}] mixed models + paired tests done")

    paired_df = pd.DataFrame(paired_rows)
    mixed_df = pd.DataFrame(mixed_rows)
    paired_df.to_csv(out / "identity_stats_paired.csv", index=False, float_format="%.6g")
    if not mixed_df.empty:
        mixed_df.to_csv(out / "identity_stats_mixed.csv", index=False, float_format="%.6g")

    # ---- DANN ID-Acc intake (report only) ----
    id_rows = []
    dann_dir = Path(args.dann_dir) if args.dann_dir else None
    candidates = []
    if dann_dir:
        candidates.append(dann_dir / "dann_results.csv")
    if args.focus_dir:
        candidates.append(Path(args.focus_dir).parent / "core_experiment" / "dann" / "dann_results.csv")
    candidates.append(Path(args.results_dir).parent / "dann" / "dann_results.csv")
    for c in candidates:
        if c.exists():
            try:
                ddf = pd.read_csv(c)
                for _, r in ddf.iterrows():
                    id_rows.append({"source": str(c), **{k: r[k] for k in ddf.columns}})
                print(f"[ID-Acc] intake from {c}")
                break
            except Exception as exc:
                print(f"[warn] could not read {c}: {exc}")
    if id_rows:
        pd.DataFrame(id_rows).to_csv(out / "identity_stats_id_acc_intake.csv", index=False, float_format="%.6g")
    else:
        print("[ID-Acc] no dann_results.csv found — skipped (report ID-Acc baseline when available)")

    # ---- §12.13 consolidated multiple comparisons ----
    mc_rows = []
    # family 1: time-domain σ/IQR/θ per mode -> Bonferroni (α/3)
    for mode in args.task_modes:
        fam = paired_df[paired_df["task_mode"] == mode]
        if fam.empty:
            continue
        pvals = fam["p_two_sided"].to_numpy(float)
        bon = apply_correction(pvals, "bonferroni")
        fdr = apply_correction(pvals, "fdr_bh")
        for (_, r), pb, pf in zip(fam.iterrows(), bon, fdr):
            mc_rows.append({"family": f"time_domain_{mode}", "term": r["metric"],
                            "p_raw": r["p_two_sided"], "bonferroni": pb, "fdr_bh": pf,
                            "sidak": np.nan,
                            "alpha_family": args.alpha / max(len(fam), 1),
                            "sig_bonferroni": bool(np.isfinite(pb) and pb < args.alpha)})
    # family 2: frequency main bands (LF/MF/TOTAL) -> Bonferroni
    bpath = (Path(args.focus_dir) / "frequency" / "band_tests.csv") if args.focus_dir else None
    if bpath is not None and bpath.exists():
        bdf = pd.read_csv(bpath)
        main_np = bdf["nperseg"].max() if "nperseg" in bdf else None
        for mode in args.task_modes:
            sel = bdf[(bdf["task_mode"] == mode) & (bdf["band"].isin(["LF", "MF", "TOTAL"]))]
            if main_np is not None:
                sel = sel[sel["nperseg"] == main_np]
            if sel.empty:
                continue
            pvals = sel["p_two_sided"].to_numpy(float)
            bon = apply_correction(pvals, "bonferroni")
            fdr = apply_correction(pvals, "fdr_bh")
            for (_, r), pb, pf in zip(sel.iterrows(), bon, fdr):
                mc_rows.append({"family": f"frequency_{mode}", "term": r["band"],
                                "p_raw": r["p_two_sided"], "bonferroni": pb, "fdr_bh": pf,
                                "sidak": np.nan, "alpha_family": args.alpha / max(len(sel), 1),
                                "sig_bonferroni": bool(np.isfinite(pb) and pb < args.alpha)})
    else:
        print(f"[warn] {bpath if bpath else 'no --focus-dir given'} - frequency family skipped "
              f"(run supplementary/focus30_frequency.py)")
    # family 3: mixed-model Condition effects -> Sidak (<=4 fixed effects)
    if not mixed_df.empty:
        for mode in args.task_modes:
            sel = mixed_df[mixed_df["task_mode"] == mode]
            if sel.empty:
                continue
            pvals = sel["p"].to_numpy(float)
            sid = apply_correction(pvals, "sidak")
            fdr = apply_correction(pvals, "fdr_bh")
            for (_, r), ps, pf in zip(sel.iterrows(), sid, fdr):
                mc_rows.append({"family": f"mixed_model_{mode}", "term": r["metric"],
                                "p_raw": r["p"], "bonferroni": np.nan, "fdr_bh": pf,
                                "sidak": ps, "alpha_family": args.alpha,
                                "sig_sidak": bool(np.isfinite(ps) and ps < args.alpha)})
    if mc_rows:
        pd.DataFrame(mc_rows).to_csv(out / "identity_stats_multiple_comparisons.csv", index=False, float_format="%.6g")

    summary = {
        "config": vars(args),
        "n_subjects": int(gamma["subject_id"].nunique()),
        "mixed_model_method": (mixed_df["method"].iloc[0] if not mixed_df.empty and "method" in mixed_df else "n/a"),
        "id_acc_intake_rows": len(id_rows),
        "n_mc_terms": len(mc_rows),
        "note": ("身份混淆受控（被试内设计 + 随机截距混合模型 (1|Subject) + LOSO + 非注视视频阴性对照 + "
                 "ID-Acc 基线），不声称身份高度解耦。多重比较：时域 σ/IQR/θ Bonferroni α=0.05/3；"
                 "频域主频段 Bonferroni；混合模型固定效应 Sidak；探索性 FDR-BH。"
                 "statsmodels 缺失时混合模型自动回退被试内固定效应估计（点估计等价）。"),
    }
    (out / "identity_stats_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    print("\n[§12.10 time-domain paired + mixed model]")
    for _, r in paired_df[paired_df["task_mode"] == "all"].iterrows():
        mm = mixed_df[(mixed_df["task_mode"] == "all") & (mixed_df["metric"] == r["metric"])]
        mmp = f"{mm.iloc[0]['p']:.2e}" if not mm.empty else "n/a"
        print(f"  {r['metric']:>9s}: paired p={r['p_two_sided']:.2e} dz={r['dz']:.2f} "
              f"consistent {int(r['n_consistent'])}/{int(r['n_subjects'])} | mixed-model p={mmp}")
    print(f"\nOutputs written to: {out.resolve()}")


if __name__ == "__main__":
    main()
