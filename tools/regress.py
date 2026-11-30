#!/usr/bin/env python
"""Number-level and hash-level regression checks for outputs/.

Dependency-free (stdlib only) on purpose: it must run on any machine, including
ones without scipy/sklearn, because it only READS result files.

Three responsibilities
----------------------
1. ``pin``    -> snapshot the ~40 headline numbers quoted in the paper/READMEs
                 into outputs/_baseline/HEADLINES.json.
2. ``check``  -> recompute them from a (possibly migrated) outputs tree and diff.
3. ``hashes`` -> verify every file under outputs/ against
                 outputs/_baseline/SHA256.txt (content integrity, migration-safe
                 because it matches by hash, not by path).

Why a separate numeric check when SHA256 already pins content?
--------------------------------------------------------------
The P3 migration *moves* files, so the SHA256 manifest no longer lines up
path-by-path.  HEADLINES.json is path-independent: it re-locates each artifact by
filename and re-reads one named cell, so "the science did not change" stays
checkable even after the tree is reorganised.

Usage
-----
    python tools/regress.py pin    --root outputs
    python tools/regress.py check  --root outputs --baseline outputs/_baseline/HEADLINES.json
    python tools/regress.py hashes --root outputs --manifest outputs/_baseline/SHA256.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Headline definitions: (key, filename, row filter, columns)
#   * filename is matched anywhere under --root (migration-proof).
#   * filter: exact-match dict on other columns; None = no row filter.
#   * columns: list of numeric columns to record (one value per key suffix).
# --------------------------------------------------------------------------
RULES: list[tuple[str, str, dict | None, list[str]]] = [
    # --- FatigueGuard discriminability (n=19) -----------------------------
    ("fg_ablation", "ablation_loso.csv", {"mode": "all", "subset": "time"},
     ["subj_macro_acc", "subj_macro_auc", "accuracy", "n_windows"]),
    ("fg_ablation_all", "ablation_loso.csv", {"mode": "all", "subset": "all"},
     ["subj_macro_acc", "subj_macro_auc"]),
    ("fg_ablation_sigma", "ablation_loso.csv", {"mode": "all", "subset": "sigma"},
     ["subj_macro_acc"]),
    ("fg_ablation_k", "ablation_loso.csv", {"mode": "all", "subset": "k"},
     ["subj_macro_acc"]),
    # --- GAIPAT cross-dataset (frozen 256/128 main grid) ------------------
    ("gaipat_loso", "w256_s128_loso.csv", {"subset": "time"},
     ["subj_macro_acc", "accuracy", "subj_macro_auc", "n_windows", "n_folds"]),
    # --- stability / permutation (group row) ------------------------------
    ("perm_sigma", "permutation_direction.csv",
     {"stat": "sigma", "subject_id": "GROUP"}, ["group_delta_obs", "p_one_tailed"]),
    ("perm_iqr", "permutation_direction.csv",
     {"stat": "iqr", "subject_id": "GROUP"}, ["group_delta_obs", "p_one_tailed"]),
    # --- compactness ------------------------------------------------------
    ("compact_sigma", "compactness_metrics.csv", {"mode": "all", "subset": "sigma"},
     ["fisher_ratio", "loso_centroid_accuracy", "fisher_p_subject_swap"]),
    ("compact_time", "compactness_metrics.csv", {"mode": "all", "subset": "time"},
     ["fisher_ratio", "loso_centroid_accuracy"]),
    ("compact_k", "compactness_metrics.csv", {"mode": "all", "subset": "k"},
     ["fisher_ratio", "fisher_p_subject_swap"]),
    # --- joint separability: the merged wide table (both conventions) ------
    # frozen  = mean + natural units + PCA fitted on the n=19 gate
    # battery = median + pooled z + PCA fitted on all subjects
    ("sep_gbf_all", "metrics.csv",
     {"grid": "w256s128", "channel": "gbf", "mode": "all", "unit": "subject",
      "aggregation": "mean", "scaling": "natural", "pca_fit": ""},
     ["SR", "SR_perm_p", "ellipse_overlap_frac_of_min", "D_between"]),
    ("sep_facial_all", "metrics.csv",
     {"grid": "w256s128", "channel": "facial", "mode": "all", "unit": "subject",
      "aggregation": "mean", "scaling": "natural", "pca_fit": "19"},
     ["SR", "SR_perm_p"]),
    # --- evaluation rigor -------------------------------------------------
    ("eval_fg_time", "eval_confusion_ci.csv",
     {"dataset": "FatigueGuard", "grid": "256/128", "subset": "time"},
     ["subj_macro_acc", "macro_ci_low", "macro_ci_high", "accuracy"]),
    ("eval_gaipat_time", "eval_confusion_ci.csv",
     {"dataset": "GAIPAT", "grid": "256/128", "subset": "time"},
     ["subj_macro_acc", "macro_ci_low", "subj_macro_auc", "accuracy"]),
    # --- distribution-level (MMD): representation family, pool 2000 -------
    ("mmd_gbf_core_low", "summary.csv",
     {"dataset": "FatigueGuard", "mode": "all", "representation": "gbf_core",
      "state_name": "low_focus", "pool": "2000"}, ["intra_mean", "inter_mean", "sep_mean"]),
    ("mmd_facial_low", "summary.csv",
     {"dataset": "FatigueGuard", "mode": "all", "representation": "facial",
      "state_name": "low_focus", "pool": "2000"}, ["sep_mean"]),
    # --- three-channel comparison (256/128 grid) --------------------------
    ("chan_gbf", "channels_discriminability.csv",
     {"window": "256", "stride": "128", "channel": "gbf", "sample": "n19",
      "feature_set": "gbf_time"}, ["macro_acc", "macro_auc"]),
    ("chan_facial", "channels_discriminability.csv",
     {"window": "256", "stride": "128", "channel": "facial", "sample": "n19",
      "feature_set": "facial_pc12"}, ["macro_acc"]),
    ("chan_eye_all4", "channels_discriminability.csv",
     {"window": "256", "stride": "128", "channel": "eye", "sample": "n19",
      "feature_set": "eye_all4"}, ["macro_acc"]),
    ("chan_sep_gbf", "metrics.csv",
     {"grid": "w256s128", "channel": "gbf", "mode": "all", "unit": "subject",
      "aggregation": "median", "scaling": "pooled_z", "pca_fit": ""},
     ["SR", "SR_perm_p"]),
    ("chan_sep_facial", "metrics.csv",
     {"grid": "w256s128", "channel": "facial", "mode": "all", "unit": "subject",
      "aggregation": "median", "scaling": "pooled_z", "pca_fit": "20"}, ["SR"]),
]

# JSON headline paths: (key, filename, dotted path)
JSON_RULES: list[tuple[str, str, str]] = [
    ("validity_mean", "validity_summary.json", "valid_ratio_group_mean"),
    ("validity_rmse_median", "validity_summary.json", "calib_rmse_px_median"),
    ("closure_openframe_median", "closure_summary.json",
     "variants.openframe.group_delta_median_of_subject_deltas"),
    ("closure_openframe_pos", "closure_summary.json",
     "variants.openframe.n_subjects_delta_positive"),
    ("closure_openframe_n", "closure_summary.json", "variants.openframe.n_subjects"),
    ("closure_openframe_p", "closure_summary.json",
     "variants.openframe.window_permutation_p"),
    ("closure_corr_upstream", "closure_summary.json",
     "closure_validation_vs_upstream.corr_vs_perclos50"),
    ("idprobe_all", "identity_probe_summary.json", "per_scope.all.macro_id_acc"),
    ("idprobe_alert", "identity_probe_summary.json", "per_scope.alert.macro_id_acc"),
    ("idprobe_fatigue", "identity_probe_summary.json", "per_scope.fatigue.macro_id_acc"),
    ("idprobe_chance", "identity_probe_summary.json", "chance"),
    ("gate_n_passed", "manipulation_summary.json", "condition_all.n_passed"),
    ("gate_pass_rate", "manipulation_summary.json", "condition_all.pass_rate"),
]

VOLATILE_KEYS = {"config", "data_root", "output_dir", "signals_dir", "results_dir",
                 "include_subjects", "include_csv", "features", "base"}

# When a filename occurs in several directories (e.g. gaipat_loso.csv exists for
# four window grids), prefer the path containing one of these hints, in order.
PATH_HINTS: dict[str, list[str]] = {
    "ablation_loso.csv": ["discriminability/"],
    "compactness_metrics.csv": ["discriminability/"],
    "permutation_direction.csv": ["discriminability/"],
    "channels_discriminability.csv": ["discriminability/"],
    "eval_confusion_ci.csv": ["discriminability/"],
    "metrics.csv": ["separability/"],
    "summary.csv": ["mmd/"],
    "w256_s128_loso.csv": ["cross_dataset/"],
    "identity_probe_summary.json": ["boundary/"],
}


def _find_files(root: Path, name: str) -> list[Path]:
    hits = [p for p in root.rglob(name) if p.is_file()]
    hints = PATH_HINTS.get(name, [])
    for hint in hints:
        preferred = [p for p in hits if hint.replace("/", os.sep) in str(p).replace("/", os.sep)]
        if preferred:
            return sorted(preferred)
    return sorted(hits)


def _read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _matches(row: dict, flt: dict | None) -> bool:
    if not flt:
        return True
    for key, want in flt.items():
        got = (row.get(key) or "").strip()
        if got != str(want).strip():
            return False
    return True


def _num(text: str) -> float | str | None:
    text = (text or "").strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return text


def collect(root: Path) -> dict:
    out: dict[str, object] = {}
    for key, name, flt, cols in RULES:
        files = _find_files(root, name)
        per_file = []
        for path in files:
            try:
                rows = _read_csv_rows(path)
            except OSError:
                continue
            for row in rows:
                if _matches(row, flt):
                    rel = path.relative_to(root).as_posix()
                    per_file.append((rel, {c: _num(row.get(c)) for c in cols}))
        if len(per_file) == 1:
            for col, val in per_file[0][1].items():
                out[f"{key}.{col}"] = val
        elif per_file:
            # ambiguous: record all, keyed by path (still comparable after a move
            # only if the path is unchanged; flagged in the report)
            for rel, vals in per_file:
                for col, val in vals.items():
                    out[f"{key}.{col}@{rel}"] = val
        else:
            out[f"{key}._MISSING"] = True

    for key, name, dotted in JSON_RULES:
        for path in _find_files(root, name):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            node: object = data
            ok = True
            for part in dotted.split("."):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    ok = False
                    break
            if ok and not isinstance(node, (dict, list)):
                if key not in out:  # first hit wins (identity_probe hint above)
                    out[key] = node
                break
    return dict(sorted(out.items()))


def compare(baseline: dict, current: dict, rel_tol: float = 1e-9) -> list[str]:
    problems: list[str] = []
    rounded: list[str] = []
    for key, old in baseline.items():
        if key not in current:
            problems.append(f"MISSING  {key}  (baseline {old!r})")
            continue
        new = current[key]
        if isinstance(old, bool) or isinstance(new, bool):
            if bool(old) != bool(new):
                problems.append(f"CHANGED  {key}: {old!r} -> {new!r}")
            continue
        if isinstance(old, (int, float)) and isinstance(new, (int, float)):
            if not (math.isclose(float(old), float(new), rel_tol=rel_tol, abs_tol=1e-12)):
                if f"{float(old):.6g}" == f"{float(new):.6g}":
                    rounded.append(f"{key}: {old!r} -> {new!r} (identical at %.6g)")
                else:
                    problems.append(f"CHANGED  {key}: {old!r} -> {new!r}")
        elif old != new:
            problems.append(f"CHANGED  {key}: {old!r} -> {new!r}")
    for key in current:
        if key not in baseline:
            problems.append(f"NEW      {key} = {current[key]!r}")
    for line in rounded:
        print("  note: identical at output precision  " + line)
    return problems


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_hashes(root: Path, manifest: Path) -> list[str]:
    recorded: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            recorded[parts[1].replace("\\", "/")] = parts[0].lower()

    current: dict[str, str] = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith("_baseline/"):
            continue
        current[rel] = sha256(path)

    problems: list[str] = []
    by_hash: dict[str, list[str]] = {}
    for rel, h in current.items():
        by_hash.setdefault(h, []).append(rel)

    moved: list[str] = []
    for rel, h in sorted(recorded.items()):
        if rel in current:
            if current[rel] != h:
                problems.append(f"CONTENT  {rel} (hash changed)")
        elif h in by_hash:
            moved.append(f"MOVED    {rel} -> {by_hash[h][0]}")
        else:
            problems.append(f"MISSING  {rel}")
    for rel in sorted(current):
        if rel not in recorded:
            problems.append(f"UNTRACKED {rel}")
    return problems + moved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["pin", "check", "hashes"])
    ap.add_argument("--root", default="outputs", type=Path)
    ap.add_argument("--baseline", default="tools/baseline/HEADLINES.json", type=Path,
                    help="pinned paper numbers (tracked; a fresh outputs/ has no _baseline/)")
    ap.add_argument("--manifest", default="tools/baseline/SHA256.txt", type=Path)
    ap.add_argument("--json-out", default=None, type=Path,
                    help="write the collected dict here (default: baseline path for pin)")
    args = ap.parse_args(argv)

    if args.mode == "pin":
        data = collect(args.root)
        out = args.json_out or args.baseline
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                       encoding="utf-8")
        print(f"pinned {len(data)} headline values -> {out}")
        return 0

    if args.mode == "check":
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        current = collect(args.root)
        problems = compare(baseline, current)
        print(f"headline values: {len(baseline)} baseline / {len(current)} current")
        if problems:
            print(f"FAIL  {len(problems)} difference(s):")
            for line in problems:
                print("  " + line)
            return 1
        print("PASS  every headline number is unchanged")
        return 0

    problems = verify_hashes(args.root, args.manifest)
    moved = [p for p in problems if p.startswith("MOVED")]
    bad = [p for p in problems if not p.startswith("MOVED")]
    print(f"files in manifest: {sum(1 for l in args.manifest.read_text(encoding='utf-8').splitlines() if l and not l.startswith('#'))}")
    for line in moved:
        print("  " + line)
    if bad:
        print(f"FAIL  {len(bad)} problem(s):")
        for line in bad:
            print("  " + line)
        return 1
    print(f"PASS  all recorded content present and unchanged ({len(moved)} relocated)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
