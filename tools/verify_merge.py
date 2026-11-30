#!/usr/bin/env python
"""Check the ``outputs/`` layout contract (post-consolidation tree).

This tool answers "is this result tree the one the code writes?" — folder set,
per-family files, and the presence/shape of the two merged tables.  It does **not**
compare numbers; run-to-run numeric evidence comes from

    python tools/compare_trees.py --old outputs_old --new outputs
    python tools/regress.py check --root outputs

Usage:
    python tools/verify_merge.py [--report]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"

#: folder -> required files (exact names) / filename prefixes (>=1 file each)
CONTRACT: dict[str, dict[str, list[str]]] = {
    "extraction": {"exact": ["main_gamma_params_table.csv", "main_frame_deviations.npz",
                             "main_extraction_summary.json",
                             "before_gamma_params_table.csv", "before_frame_deviations.npz",
                             "before_extraction_summary.json"]},
    "operator": {"exact": ["operator_features_n19.csv", "operator_features_n20.csv",
                           "operator_build_summary.json"]},
    "gate": {"exact": ["included_subjects.csv", "per_subject_pass.csv",
                       "manipulation_stats.csv", "manipulation_summary.json"]},
    "validity": {"prefix": ["full_", "local_"],
                 "exact": ["validity_summary.json", "validframe_check_summary.json"]},
    "discriminability": {"exact": ["ablation_loso.csv", "ablation_per_subject_loso.csv",
                                   "ablation_summary.json", "compactness_metrics.csv",
                                   "permutation_direction.csv", "eval_confusion_ci.csv",
                                   "eval_summary.json", "channels_discriminability.csv",
                                   "channels_summary.json"],
                         "prefix": ["n20_"]},
    "separability": {"exact": ["metrics.csv", "summary.json"],
                     "prefix": ["ellipses_frozen_", "ellipses_battery_"]},
    "mmd": {"exact": ["per_subject.csv", "summary.csv"]},
    "cross_dataset": {"prefix": [f"{g}_" for g in
                                 ("w128_s64", "w256_s128", "w256_s256", "w128_s128")]},
    "controls": {"prefix": ["nongaze_", "closure_", "artifact_"]},
    "boundary": {"prefix": ["profile_", "timecourse_", "dynamics_", "identity_stats_",
                            "identity_probe_"]},
    "sensitivity": {"exact": ["tf_asymmetry_summary.json", "tf_before_ablation_loso.csv"],
                    "prefix": ["tf_before_operator_"]},
    "figures": {"prefix": ["fig1_", "fig3_", "fig4_", "checkpoint_"]},
    "reports": {"prefix_any": ["experiment_report", "result_", "run_"]},
}

#: families whose folder may legitimately be absent (nothing is written by code)
OPTIONAL_FAMILIES = {"reports"}

MERGED_TABLES = {
    "separability/metrics.csv": ["channel", "mode", "unit", "aggregation", "scaling",
                                 "pca_fit", "SR"],
    "mmd/summary.csv": ["channel", "grid", "pool", "representation", "sep_mean"],
}


def _read_csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return next(csv.reader(fh))


def check_dirs() -> list[str]:
    actual = {p.name for p in OUTPUTS.iterdir() if p.is_dir()}
    expected = set(CONTRACT)
    problems = [f"missing folder {m}/" for m in sorted(expected - actual - OPTIONAL_FAMILIES)]
    problems += [f"unexpected folder {e}/ (keep the tree at 13 families)"
                 for e in sorted(actual - expected)]
    return problems


def check_contract() -> list[str]:
    problems = []
    for fam, spec in CONTRACT.items():
        d = OUTPUTS / fam
        if not d.is_dir():
            if fam in OPTIONAL_FAMILIES:
                continue
            problems.append(f"missing folder {fam}/")
            continue
        names = [p.name for p in d.iterdir() if p.is_file()]
        if not names and fam in OPTIONAL_FAMILIES:
            continue
        for exact in spec.get("exact", []):
            if exact not in names:
                problems.append(f"{fam}/: missing {exact}")
        for pref in spec.get("prefix", []):
            if not any(n.startswith(pref) for n in names):
                problems.append(f"{fam}/: no file with prefix {pref!r}")
        any_pref = spec.get("prefix_any")
        if any_pref and not any(n.startswith(tuple(any_pref)) for n in names):
            problems.append(f"{fam}/: no file with any of the prefixes {any_pref}")
    return problems


def check_merged_tables() -> list[str]:
    problems = []
    for rel, cols in MERGED_TABLES.items():
        path = OUTPUTS / rel
        if not path.exists():
            problems.append(f"missing merged table {rel} (run the consolidating experiment)")
            continue
        header = _read_csv_header(path)
        missing = [c for c in cols if c not in header]
        if missing:
            problems.append(f"{rel}: missing column(s) {missing}")
    # row counts / label sanity
    sep = OUTPUTS / "separability" / "metrics.csv"
    if sep.exists():
        with sep.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        convs = {(r["aggregation"], r["scaling"]) for r in rows}
        if len(convs) < 2:
            problems.append(f"separability/metrics.csv: expected both conventions, got {convs}")
        units = {r["unit"] for r in rows}
        if not {"subject", "window"} <= units:
            problems.append(f"separability/metrics.csv: expected subject+window units, got {units}")
    mmd = OUTPUTS / "mmd" / "summary.csv"
    if mmd.exists():
        with mmd.open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        pools = {r["pool"] for r in rows}
        if len(pools) < 2:
            problems.append(f"mmd/summary.csv: expected representation + channel pools, got {pools}")
    return problems


WARNINGS: list[str] = []


def check_pending() -> list[str]:
    """Non-fatal: flag artefacts a *pre-fix* run could not produce."""
    mmd = OUTPUTS / "mmd"
    if (mmd / "summary.csv").exists() and not any(mmd.glob("separability_bars*")):
        WARNINGS.append("mmd/separability_bars figure is missing (the pre-fix plot crashed on "
                        "duplicate labels; fixed in code — re-run `gbf.py mmd`)")
    if (mmd / "mmd_summary.json").exists() and not (mmd / "summary.json").exists():
        WARNINGS.append(
            "mmd/mmd_summary.json comes from the pre-fix run (json name was mmd_summary.json) "
            "and the bars figure is missing because duplicate representation labels broke the "
            "plot — both are fixed in code; re-run `gbf.py mmd` to complete this folder")
    return []


def check_naming() -> list[str]:
    """Catch the two name bugs that broke runs on 2026-11-28."""
    problems = []
    stale = list((OUTPUTS / "extraction").glob("maingamma*")) + \
            list((OUTPUTS / "extraction").glob("mainframe*")) + \
            list((OUTPUTS / "extraction").glob("beforegamma*")) + \
            list((OUTPUTS / "extraction").glob("beforeframe*"))
    for p in stale:
        problems.append(f"mis-prefixed extraction file {p.relative_to(OUTPUTS)} (should be main_*/before_*)")
    for p in (OUTPUTS / "sensitivity").glob("tf_before_operator_operator_*"):
        problems.append(f"double-prefixed file {p.relative_to(OUTPUTS)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true", help="write docs/outputs_layout_report.md")
    args = ap.parse_args(argv)

    checks = [("folder set", check_dirs),
              ("per-family contract", check_contract),
              ("merged tables", check_merged_tables),
              ("pending artefacts", check_pending),
              ("filename hygiene", check_naming)]
    failed = 0
    report = ["# outputs/ layout verification", ""]
    for title, fn in checks:
        print(f"[{title}]")
        problems = fn()
        if problems:
            failed += 1
            for line in problems:
                print("  " + line)
            report += [f"## {title}: FAIL", ""] + [f"- {p}" for p in problems] + [""]
        else:
            print("  ok")
            report += [f"## {title}: ok", ""]

    files = [p for p in OUTPUTS.rglob("*") if p.is_file()]
    per_dir: dict[str, int] = {}
    for p in files:
        top = p.relative_to(OUTPUTS).parts[0]
        per_dir[top] = per_dir.get(top, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(per_dir.items()))
    print(f"\n{len(files)} files: {summary}")
    report += ["## files per family", "", summary, ""]
    if args.report:
        out = ROOT / "docs" / "outputs_layout_report.md"
        out.write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")

    for w in WARNINGS:
        print(f"\nnote: {w}")
        report += ["## notes", "", f"- {w}", ""]
    print("\nPASS" if not failed else f"\nFAIL ({failed} check group(s))")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
