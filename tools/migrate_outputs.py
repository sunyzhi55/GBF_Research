#!/usr/bin/env python
"""One-shot, reversible relocation of ``outputs/`` into the 13-folder layout.

Two stages are supported and both are pure ``rename`` operations — no result file
is recomputed, edited or dropped:

* ``--layout v1`` (2026-11-27) : flat pre-refactor tree -> semantic groups.
* ``--layout v2`` (2026-11-28) : groups -> **one folder per result family**, with
  every variation expressed by a filename prefix (``n20_``, ``tf_before_``,
  ``w256_s128_``) instead of a nested directory.  A handful of tables that the
  consolidated experiments replace are kept with a ``legacy_`` prefix so no
  historical number disappears before the first re-run.

Usage
-----
    python tools/migrate_outputs.py --check          # plan for the next layout
    python tools/migrate_outputs.py --apply --layout v2
    python tools/migrate_outputs.py --verify-hashes  # baseline vs current, chained
    python tools/migrate_outputs.py --reverse --layout v2
    python tools/migrate_outputs.py --report         # rewrite MIGRATION.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
MAP_PATH = OUTPUTS / "_baseline" / "migration_map.json"
MANIFEST_PATH = OUTPUTS / "_baseline" / "SHA256.txt"

# ──────────────────────────────────────────────────────────────────────
# v1: pre-refactor flat tree -> semantic groups (already applied 2026-11-27)
# ──────────────────────────────────────────────────────────────────────
MOVES: list[tuple[str, str]] = [
    ("experiment_report.md", "reports/experiment_report.md"),
    ("result_20261127.out", "reports/run_20261127.log"),
    ("core_experiment/extraction", "extraction/main"),
    ("core_experiment/extraction_before_calibrate", "extraction/before_calibrate"),
    ("focus30_n19/operator", "operator"),
    ("focus30_n19/state_manipulation", "gate/state_manipulation"),
    ("focus30_n19/validity", "validity/full"),
    ("focus30_n19/validframe_check", "validity/local"),
    ("focus30_n19/ablation", "claims/ablation/main"),
    ("focus30_n19/compactness", "claims/compactness/main"),
    ("focus30_n19/permutation", "claims/permutation/main"),
    ("focus30_n19/separability", "claims/separability"),
    ("focus30_n19/mmd", "claims/mmd"),
    ("focus30_n19/cross_dataset", "claims/cross_dataset/w128_s64"),
    ("focus30_n19/cross_dataset_w256", "claims/cross_dataset/w256_s128"),
    ("focus30_n19/cross_dataset_w256_nonoverlap", "claims/cross_dataset/w256_s256"),
    ("focus30_n19/cross_dataset_w128_nonoverlap", "claims/cross_dataset/w128_s128"),
    ("focus30_n19/eval_metrics", "rigor/eval_metrics"),
    ("focus30_n19/nongaze", "controls/nongaze"),
    ("focus30_n19/channel_comparison", "controls/channel_comparison"),
    ("focus30_n19/closure_sensitivity", "controls/closure_sensitivity"),
    ("focus30_n19/artifact_control", "controls/artifact_control"),
    ("focus30_n19/boundary", "boundary/profile"),
    ("focus30_n19/timecourse", "boundary/timecourse"),
    ("focus30_n19/dynamics", "boundary/dynamics"),
    ("focus30_n19/identity", "boundary/identity/stats"),
    ("focus30_n19/identity_probe", "boundary/identity/probe"),
    ("focus30_n19/operator_before", "sensitivity/tf_calibration/operator"),
    ("focus30_n19/ablation_before", "sensitivity/tf_calibration/ablation"),
    ("focus30_n19/tf_asymmetry", "sensitivity/tf_calibration/tf_asymmetry"),
    ("focus30_n19/figures", "figures/main"),
    ("focus30_n19/ablation_n20", "sensitivity/n20/ablation"),
    ("focus30_n19/compactness_n20", "sensitivity/n20/compactness"),
    ("focus30_n19/permutation_n20", "sensitivity/n20/permutation"),
]

#: v1 deleted these because they were byte-identical copies of a kept file
DUPLICATES: list[tuple[str, str, str]] = []

# ──────────────────────────────────────────────────────────────────────
# v2: one folder per result family (2026-11-28)
#   (old directory, new directory, {old basename: new basename})
#   "*" as a key means "keep the basename".
# ──────────────────────────────────────────────────────────────────────
V2_DIR_RULES: list[tuple[str, str, dict[str, str]]] = [
    # ---- extraction: one flat folder, main_/before_ prefixes -------------
    ("extraction/main", "extraction", {
        "gamma_params_table.csv": "main_gamma_params_table.csv",
        "gamma_params_aggregated.csv": "main_gamma_params_aggregated.csv",
        "facial_pca_window_features.csv": "main_facial_pca_window_features.csv",
        "frame_deviations.npz": "main_frame_deviations.npz",
        "extraction_summary.json": "main_extraction_summary.json",
    }),
    ("extraction/before_calibrate", "extraction", {
        "gamma_params_table.csv": "before_gamma_params_table.csv",
        "gamma_params_aggregated.csv": "before_gamma_params_aggregated.csv",
        "facial_pca_window_features.csv": "before_facial_pca_window_features.csv",
        "frame_deviations.npz": "before_frame_deviations.npz",
        "extraction_summary.json": "before_extraction_summary.json",
    }),
    # ---- gate / operator: filenames stay, folder flattened ---------------
    ("gate/state_manipulation", "gate", {"*": "*"}),
    ("operator", "operator", {"*": "*"}),
    # ---- validity: full_/local_ prefixes ---------------------------------
    ("validity/full", "validity", {
        "validity_by_condition.csv": "full_validity_by_condition.csv",
        "split_half_reliability.csv": "full_split_half_reliability.csv",
        "validframe_closed_eye_check.csv": "full_validframe_closed_eye_check.csv",
        "validity_summary.json": "validity_summary.json",
    }),
    ("validity/local", "validity", {
        "validframe_closed_eye_check.csv": "local_validframe_closed_eye_check.csv",
        "validframe_check_summary.json": "validframe_check_summary.json",
    }),
    # ---- discriminability: everything LOSO / geometry --------------------
    ("claims/ablation/main", "discriminability", {
        "feature_ablation_loso.csv": "ablation_loso.csv",
        "per_subject_loso.csv": "ablation_per_subject_loso.csv",
        "feature_ablation_summary.json": "ablation_summary.json",
    }),
    ("sensitivity/n20/ablation", "discriminability", {
        "feature_ablation_loso.csv": "n20_ablation_loso.csv",
        "per_subject_loso.csv": "n20_ablation_per_subject_loso.csv",
        "feature_ablation_summary.json": "n20_ablation_summary.json",
    }),
    ("claims/compactness/main", "discriminability", {
        "compactness_metrics.csv": "compactness_metrics.csv",
        "compactness_loso_per_subject.csv": "compactness_per_subject.csv",
        "compactness_summary.json": "compactness_summary.json",
    }),
    ("sensitivity/n20/compactness", "discriminability", {
        "compactness_metrics.csv": "n20_compactness_metrics.csv",
        "compactness_loso_per_subject.csv": "n20_compactness_per_subject.csv",
        "compactness_summary.json": "n20_compactness_summary.json",
    }),
    ("claims/permutation/main", "discriminability", {
        "permutation_correct_direction.csv": "permutation_direction.csv",
        "permutation_summary.json": "permutation_summary.json",
    }),
    ("sensitivity/n20/permutation", "discriminability", {
        "permutation_correct_direction.csv": "n20_permutation_direction.csv",
        "permutation_summary.json": "n20_permutation_summary.json",
    }),
    ("rigor/eval_metrics", "discriminability", {"*": "*"}),
    ("controls/channel_comparison", "discriminability", {
        "discriminability.csv": "channels_discriminability.csv",
        "direction.csv": "channels_direction.csv",
        "compactness.csv": "channels_compactness.csv",
        "summary.json": "channels_summary.json",
    }),
    # ---- separability / mmd: legacy tables kept, new ones replace them ---
    ("claims/separability", "separability", {
        "separability_metrics.csv": "legacy_frozen_metrics.csv",
        "separability_summary.json": "legacy_frozen_summary.json",
        "separability_ellipses_all.png": "ellipses_frozen_all.png",
        "separability_ellipses_all.pdf": "ellipses_frozen_all.pdf",
        "separability_ellipses_easy.png": "ellipses_frozen_easy.png",
        "separability_ellipses_easy.pdf": "ellipses_frozen_easy.pdf",
        "separability_ellipses_hard.png": "ellipses_frozen_hard.png",
        "separability_ellipses_hard.pdf": "ellipses_frozen_hard.pdf",
    }),
    ("claims/mmd", "mmd", {
        "mmd_per_subject.csv": "legacy_per_subject.csv",
        "mmd_summary.csv": "legacy_summary.csv",
        "mmd_summary.json": "legacy_summary.json",
        "mmd_separability_bars.png": "separability_bars.png",
        "mmd_separability_bars.pdf": "separability_bars.pdf",
    }),
    # ---- cross-dataset: flat, grid-prefixed ------------------------------
    ("claims/cross_dataset/w128_s64", "cross_dataset", {
        "gaipat_operator_features.csv": "w128_s64_gaipat_operator_features.csv",
        "gaipat_loso.csv": "w128_s64_loso.csv",
        "gaipat_per_subject_loso.csv": "w128_s64_per_subject_loso.csv",
        "gaipat_compactness.csv": "w128_s64_compactness.csv",
        "cross_dataset_boundary.md": "w128_s64_boundary.md",
        "cross_dataset_summary.json": "w128_s64_summary.json",
    }),
    ("claims/cross_dataset/w256_s128", "cross_dataset", {
        "gaipat_operator_features.csv": "w256_s128_gaipat_operator_features.csv",
        "gaipat_loso.csv": "w256_s128_loso.csv",
        "gaipat_per_subject_loso.csv": "w256_s128_per_subject_loso.csv",
        "gaipat_compactness.csv": "w256_s128_compactness.csv",
        "cross_dataset_boundary.md": "w256_s128_boundary.md",
        "cross_dataset_summary.json": "w256_s128_summary.json",
    }),
    ("claims/cross_dataset/w256_s256", "cross_dataset", {
        "gaipat_operator_features.csv": "w256_s256_gaipat_operator_features.csv",
        "gaipat_loso.csv": "w256_s256_loso.csv",
        "gaipat_per_subject_loso.csv": "w256_s256_per_subject_loso.csv",
        "gaipat_compactness.csv": "w256_s256_compactness.csv",
        "cross_dataset_boundary.md": "w256_s256_boundary.md",
        "cross_dataset_summary.json": "w256_s256_summary.json",
    }),
    ("claims/cross_dataset/w128_s128", "cross_dataset", {
        "gaipat_operator_features.csv": "w128_s128_gaipat_operator_features.csv",
        "gaipat_loso.csv": "w128_s128_loso.csv",
        "gaipat_per_subject_loso.csv": "w128_s128_per_subject_loso.csv",
        "gaipat_compactness.csv": "w128_s128_compactness.csv",
        "cross_dataset_boundary.md": "w128_s128_boundary.md",
        "cross_dataset_summary.json": "w128_s128_summary.json",
    }),
    # ---- controls --------------------------------------------------------
    ("controls/nongaze", "controls", {"*": "*"}),
    ("controls/closure_sensitivity", "controls", {
        "closure_window_features.csv": "closure_window_features.csv",
        "closure_sensitivity_per_subject.csv": "closure_per_subject.csv",
        "closure_summary.json": "closure_summary.json",
    }),
    ("controls/artifact_control", "controls", {"*": "*"}),
    # ---- boundary --------------------------------------------------------
    ("boundary/profile", "boundary", {
        "per_subject_profile.csv": "profile_per_subject.csv",
        "failure_cases.csv": "profile_failure_cases.csv",
        "failure_mode_clustering.csv": "profile_failure_modes.csv",
        "boundary_statement.md": "profile_statement.md",
        "boundary_summary.json": "profile_summary.json",
    }),
    ("boundary/timecourse", "boundary", {"*": "*"}),
    ("boundary/timecourse/figures", "boundary", {"*": "*"}),
    ("boundary/dynamics", "boundary", {
        "gaze_dynamics_features.csv": "dynamics_features.csv",
        "gaze_dynamics_tests.csv": "dynamics_tests.csv",
        "gaze_dynamics_increment.json": "dynamics_increment.json",
    }),
    ("boundary/identity/stats", "boundary", {
        "time_domain_paired.csv": "identity_stats_paired.csv",
        "mixed_models.csv": "identity_stats_mixed.csv",
        "multiple_comparisons.csv": "identity_stats_multiple_comparisons.csv",
        "identity_summary.json": "identity_stats_summary.json",
    }),
    ("boundary/identity/probe", "boundary", {
        "per_subject.csv": "identity_probe_per_subject.csv",
        "folds.csv": "identity_probe_folds.csv",
        "summary.json": "identity_probe_summary.json",
    }),
    # ---- sensitivity -----------------------------------------------------
    ("sensitivity/tf_calibration/operator", "sensitivity", {
        "operator_features_n19.csv": "tf_before_operator_features_n19.csv",
        "operator_features_n20.csv": "tf_before_operator_features_n20.csv",
        "operator_build_summary.json": "tf_before_operator_build_summary.json",
    }),
    ("sensitivity/tf_calibration/ablation", "sensitivity", {
        "feature_ablation_loso.csv": "tf_before_ablation_loso.csv",
        "per_subject_loso.csv": "tf_before_ablation_per_subject_loso.csv",
        "feature_ablation_summary.json": "tf_before_ablation_summary.json",
    }),
    ("sensitivity/tf_calibration/tf_asymmetry", "sensitivity", {
        "per_subject.csv": "tf_asymmetry_per_subject.csv",
        "summary.json": "tf_asymmetry_summary.json",
    }),
    # ---- figures / reports ----------------------------------------------
    ("figures/main", "figures", {"*": "*"}),
    ("reports", "reports", {"*": "*"}),
]

#: whole-directory rules with a suffix added to every filename:
#:   (old directory, new directory, suffix inserted before the extension)
V2_GLOB_RULES: list[tuple[str, str, str]] = [
    ("extraction/main/checkpoint", "figures", "_main"),
    ("extraction/before_calibrate/checkpoint", "figures", "_before"),
]

#: files that change folder entirely (channel battery leftovers kept as legacy)
V2_FILE_RULES: list[tuple[str, str]] = [
    ("controls/channel_comparison/separability.csv",
     "separability/legacy_channel_battery_separability.csv"),
    ("controls/channel_comparison/mmd.csv", "mmd/legacy_channel_battery_mmd.csv"),
    ("controls/channel_comparison/ellipses_256_128.png", "figures/channel_ellipses_256_128.png"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ──────────────────────────────────────────────────────────────────────
# planning
# ──────────────────────────────────────────────────────────────────────
def _v1_relocate(rel: str) -> str:
    for old, new in MOVES:
        if rel == old:
            return new
        if rel.startswith(old + "/"):
            return new + rel[len(old):]
    return rel


def _v2_relocate(rel: str) -> str:
    for old_file, new_file in V2_FILE_RULES:
        if rel == old_file:
            return new_file
    for old_dir, new_dir, suffix in V2_GLOB_RULES:
        if rel.startswith(old_dir + "/"):
            name = rel[len(old_dir) + 1:]
            stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
            return f"{new_dir}/{stem}{suffix}.{ext}" if ext else f"{new_dir}/{name}"
    for old_dir, new_dir, names in V2_DIR_RULES:
        if rel == old_dir or rel.startswith(old_dir + "/"):
            rest = rel[len(old_dir):].lstrip("/")
            head = rest.split("/")[0]
            tail = "/" + rest.split("/", 1)[1] if "/" in rest else ""
            new_name = names.get(head, names.get("*"))
            if new_name is None:
                continue
            if new_name == "*":
                new_name = head
            return f"{new_dir}/{new_name}{tail}"
    return rel


def relocate(rel: str, layout: str) -> str:
    """Map a pre-v1 path to the current layout (chained relocation)."""
    out = _v1_relocate(rel)
    if layout in ("v2", "current"):
        out = _v2_relocate(out)
    return out


def plan_v2() -> tuple[list[tuple[Path, Path]], list[str]]:
    moves, problems = [], []
    seen: set[Path] = set()
    file_rule_srcs = {old for old, _new in V2_FILE_RULES}
    for old_dir, new_dir, names in V2_DIR_RULES:
        src_dir = OUTPUTS / old_dir
        if not src_dir.is_dir():
            continue
        for f in sorted(p for p in src_dir.glob("*") if p.is_file()):
            if f.relative_to(OUTPUTS).as_posix() in file_rule_srcs:
                continue
            if f.parent.relative_to(OUTPUTS).as_posix() in {d for d, _n, _s in V2_GLOB_RULES}:
                continue
            head = f.relative_to(src_dir).as_posix()
            base = head.split("/")[0]
            new_name = names.get(base, names.get("*"))
            if new_name is None:
                problems.append(f"UNMAPPED {old_dir}/{head}")
                continue
            if new_name == "*":
                new_name = base
            rest = head[len(base):]
            dst = OUTPUTS / new_dir / (new_name + rest) if rest else OUTPUTS / new_dir / new_name
            if dst in seen:
                problems.append(f"DEST COLLISION {dst.relative_to(OUTPUTS)}")
                continue
            if dst == f:
                continue
            seen.add(dst)
            if dst.exists():
                problems.append(f"DEST EXISTS {dst.relative_to(OUTPUTS)} (from {old_dir}/{head})")
                continue
            moves.append((f, dst))
    for old_dir, new_dir, suffix in V2_GLOB_RULES:
        src_dir = OUTPUTS / old_dir
        if not src_dir.is_dir():
            continue
        for f in sorted(p for p in src_dir.glob("*") if p.is_file()):
            dst = OUTPUTS / new_dir / f"{f.stem}{suffix}{f.suffix}"
            if dst.exists():
                problems.append(f"DEST EXISTS {dst.relative_to(OUTPUTS)} (from {old_dir}/{f.name})")
                continue
            moves.append((f, dst))
            seen.add(dst)

    for old_file, new_file in V2_FILE_RULES:
        src, dst = OUTPUTS / old_file, OUTPUTS / new_file
        if not src.exists():
            continue
        if dst.exists():
            problems.append(f"DEST EXISTS {new_file}")
            continue
        seen.add(dst)
        moves.append((src, dst))
    return moves, problems


def prune_empty_dirs() -> None:
    for path in sorted((p for p in OUTPUTS.rglob("*") if p.is_dir()),
                       key=lambda p: len(p.parts), reverse=True):
        if "_baseline" in path.parts:
            continue
        try:
            if not any(path.iterdir()):
                path.rmdir()
                print(f"  prune  {path.relative_to(OUTPUTS).as_posix()}/")
        except OSError:
            pass


def apply_v2(moves: list[tuple[Path, Path]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        old_rel = src.relative_to(OUTPUTS).as_posix()
        new_rel = dst.relative_to(OUTPUTS).as_posix()
        mapping[old_rel] = new_rel
        print(f"  move   {old_rel}  ->  {new_rel}")
    return mapping


def write_map(stage: str, mapping: dict[str, str]) -> None:
    MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {"v1": {"moves": dict(MOVES), "deleted": DUPLICATES}}
    if MAP_PATH.exists():
        try:
            data.update(json.loads(MAP_PATH.read_text(encoding="utf-8")))
        except ValueError:
            pass
    data[stage] = {"moves": mapping}
    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_report() -> None:
    lines = ["# outputs/ migration history", "",
             "Generated by `tools/migrate_outputs.py`. Pure renames: every result file",
             "keeps its content (and, since 2026-11-28, its numbers) — only the folder",
             "and the filename prefix change.", "",
             "## v1 — flat tree → semantic groups (2026-11-27)", "",
             "| before | after |", "|---|---|"]
    for old, new in sorted(dict(MOVES).items()):
        lines.append(f"| `{old}/` | `{new}/` |")
    lines += ["", "## v2 — semantic groups → one folder per result family (2026-11-28)", "",
              "Rule: **variation is a filename prefix, not a directory** (`n20_`, `tf_before_`,",
              "`w256_s128_`, `full_`/`local_`, `channels_`, `identity_probe_`, …).", "",
              "| before | after |", "|---|---|"]
    for old_dir, new_dir, names in V2_DIR_RULES:
        sample = {k: v for k, v in names.items() if k != "*"}
        detail = ", ".join(f"`{k}`→`{v}`" for k, v in list(sample.items())[:3])
        lines.append(f"| `{old_dir}/` | `{new_dir}/` ({detail}{' …' if len(sample) > 3 else ''}) |")
    if V2_FILE_RULES:
        lines += ["", "Files that changed folder:", ""]
        for old_file, new_file in V2_FILE_RULES:
            lines.append(f"- `{old_file}` → `{new_file}`")
    lines += ["", "## Undo", "",
              "```bash",
              "python tools/migrate_outputs.py --reverse --layout v2",
              "```"]
    (OUTPUTS / "MIGRATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  wrote  outputs/MIGRATION.md")


# ──────────────────────────────────────────────────────────────────────
# verification / reverse
# ──────────────────────────────────────────────────────────────────────
def verify_hashes(layout: str) -> int:
    if not MANIFEST_PATH.exists():
        print(f"missing {MANIFEST_PATH}")
        return 1
    recorded: dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        recorded[rel.replace("\\", "/")] = digest.lower()

    problems, ok = [], 0
    for rel, digest in sorted(recorded.items()):
        new_rel = relocate(rel, layout)
        path = OUTPUTS / new_rel
        if not path.exists():
            problems.append(f"MISSING  {rel} (expected at {new_rel})")
            continue
        if sha256(path) != digest:
            problems.append(f"CONTENT  {new_rel} changed")
        else:
            ok += 1
    print(f"checked {len(recorded)} baseline files: {ok} unchanged, {len(problems)} problem(s)")
    for line in problems[:40]:
        print("  " + line)
    return 0 if not problems else 1


def reverse_v2() -> int:
    if not MAP_PATH.exists():
        print("no migration_map.json")
        return 1
    data = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    mapping = data.get("v2", {}).get("moves", {})
    for old, new in sorted(mapping.items(), reverse=True):
        src, dst = OUTPUTS / new, OUTPUTS / old
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        print(f"  restored  {old}")
    data.pop("v2", None)
    MAP_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("reverse v2 complete")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layout", default="v2", choices=["v1", "v2"])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="print the plan (default)")
    group.add_argument("--apply", action="store_true")
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--verify-hashes", action="store_true")
    group.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    if args.verify_hashes:
        return verify_hashes(args.layout)
    if args.report:
        write_report()
        return 0
    if args.reverse:
        return reverse_v2() if args.layout == "v2" else 1
    if args.layout != "v2":
        raise SystemExit("only --layout v2 is supported by this revision (v1 already applied)")

    moves, problems = plan_v2()
    print(f"plan: {len(moves)} file(s) for layout v2")
    for src, dst in moves:
        print(f"  move   {src.relative_to(OUTPUTS).as_posix()}  ->  {dst.relative_to(OUTPUTS).as_posix()}")
    if problems:
        print("problems:")
        for line in problems:
            print("  " + line)
    if not args.apply:
        print("\n(dry run - pass --apply to execute)")
        return 0 if not problems else 1

    mapping = apply_v2(moves)
    write_map("v2", mapping)
    write_report()
    prune_empty_dirs()
    print("\ndone. next: python tools/verify_merge.py && python tools/make_manifest.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
