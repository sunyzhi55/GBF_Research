#!/usr/bin/env python
"""Compare two ``outputs/`` trees and classify every difference.

Typical use: an old result tree (before a refactor, or a previous server run)
against the current one. Because a re-run legitimately rewrites a few things,
comparing bytes alone is useless — this tool pairs files through the migration
map and then explains *why* each pair differs:

  IDENTICAL        byte-for-byte equal
  JSON_CONFIG      only the ``config`` block differs (paths/flag names)
  JSON_VALUES      a value outside ``config`` differs -> must be reviewed
  CSV_FORMAT       same numbers, different text (e.g. "1" vs "1.0")
  CSV_VALUES       a number changed -> must be reviewed
  PDF              cannot be compared (matplotlib embeds CreationDate)
  LOG              run log (never comparable)
  ONLY_OLD/ONLY_NEW

    python tools/compare_trees.py --old outputs_old --new outputs
    python tools/compare_trees.py --old outputs_old --new outputs --md report.md

Exit code is 0 when nothing needs review (IDENTICAL/JSON_CONFIG/CSV_FORMAT/PDF/LOG),
1 when any JSON_VALUES / CSV_VALUES / unmatched-dir issue is found.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP = ROOT / "outputs" / "_baseline" / "migration_map.json"

IGNORED_TOP = {"_baseline", "MANIFEST.json", "MIGRATION.md", "README.md"}
IGNORED_JSON_KEYS = {"config"}      # every summary dumps vars(args) here
PATH_KEYS = ("include_csv", "include_subjects", "data_root", "results_dir", "output_dir",
             "focus_dir", "signals_dir", "gaipat_root", "gaipat_grid", "features",
             "features_n20", "gaipat_features", "per_subject_loso", "per_subject_loso_n20",
             "manipulation_dir", "before_gamma_table", "after_gamma_table",
             "before_loso", "after_loso", "eye_csv", "eye_metrics_dir")
TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt", ".log", ".out"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _migration_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "mig", str(ROOT / "tools" / "migrate_outputs.py"))
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)
    return mig


def load_migration(map_path: Path):
    """Return ``(v1_moves, v2_relocate)``.

    ``v1_moves`` maps a pre-refactor directory to its semantic group; the v2
    relocator then renames files inside that group (prefixes, flat
    ``cross_dataset``/``extraction``).  The table lives in
    ``tools/migrate_outputs.py``, which is authoritative, so it works even when a
    fresh server tree has no ``outputs/_baseline/`` map file.
    """
    mig = _migration_tool()
    v1: dict[str, str] = dict(mig.MOVES)
    if map_path.exists():
        try:
            data = json.loads(map_path.read_text(encoding="utf-8"))
            stored = data.get("moves") or data.get("v1", {}).get("moves")
            if stored:
                v1 = dict(stored)
        except ValueError:
            pass
    return v1, mig._v2_relocate


def relocate(rel: str, v1: dict[str, str], v2_reloc) -> str:
    """Pre-refactor path -> current path (v1 dir mapping, then the v2 file rules)."""
    for src, dst in v1.items():
        if rel == src:
            return v2_reloc(dst)
        if rel.startswith(src + "/"):
            return v2_reloc(dst + rel[len(src):])
    return v2_reloc(rel)


def build_pairing(old_root: Path, new_root: Path, v1: dict[str, str], v2_reloc) -> dict[Path, Path]:
    """old file -> new file, applying both migration stages to every path."""
    pairs: dict[Path, Path] = {}
    for old in sorted(old_root.rglob("*")):
        if not old.is_file():
            continue
        rel = old.relative_to(old_root).as_posix()
        pairs[old] = new_root / relocate(rel, v1, v2_reloc)
    return pairs


# ── comparators ─────────────────────────────────────────────────────────────
def compare_json(old: Path, new: Path) -> tuple[str, str]:
    try:
        a = json.loads(old.read_text(encoding="utf-8"))
        b = json.loads(new.read_text(encoding="utf-8"))
    except ValueError as exc:
        return "JSON_VALUES", f"unreadable JSON ({exc})"

    def strip(node, top=False):
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items()
                    if not (top and (k in IGNORED_JSON_KEYS or k in PATH_KEYS))}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    if not isinstance(a, dict) or not isinstance(b, dict):
        if a == b:
            return "IDENTICAL", ""
        return "JSON_VALUES", _first_json_difference(a, b)

    path_changed = sorted(
        k for k in PATH_KEYS
        if isinstance(a.get(k), str) and isinstance(b.get(k), str) and a[k] != b[k])

    ca, cb = strip(a, top=True), strip(b, top=True)
    if ca == cb:
        changed = sorted(set(a.get("config", {})) ^ set(b.get("config", {})))
        config_diffs = [k for k in (a.get("config") or {}) if a["config"].get(k) != b["config"].get(k)]
        if changed or config_diffs or path_changed:
            parts = []
            if changed:
                parts.append(f"config keys changed: {', '.join(changed[:6])}")
            if config_diffs:
                parts.append(f"config values changed: {', '.join(config_diffs[:6])}")
            if path_changed:
                parts.append(f"paths changed: {', '.join(path_changed[:6])}")
            return "JSON_CONFIG", "; ".join(parts)
        return "IDENTICAL", ""

    return "JSON_VALUES", _first_json_difference(ca, cb)


def _first_json_difference(a, b, prefix: str = "") -> str:
    if type(a) is not type(b):
        return f"{prefix or '<root>'}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                return f"{prefix}.{key}: added"
            if key not in b:
                return f"{prefix}.{key}: removed"
            if a[key] != b[key]:
                return _first_json_difference(a[key], b[key], f"{prefix}.{key}" if prefix else key)
        return prefix or "?"
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{prefix}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return _first_json_difference(x, y, f"{prefix}[{i}]")
        return prefix or "?"
    return f"{prefix or '<root>'}: {a!r} vs {b!r}"


def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def compare_csv(old: Path, new: Path) -> tuple[str, str]:
    fa, ra = _read_csv(old)
    fb, rb = _read_csv(new)
    if fa != fb:
        return "CSV_VALUES", f"header differs: {set(fa) ^ set(fb)}"
    if len(ra) != len(rb):
        return "CSV_VALUES", f"row count {len(ra)} vs {len(rb)}"

    text_diff = value_diff = 0
    first = ""
    worst = 0.0
    for i, (row_a, row_b) in enumerate(zip(ra, rb)):
        for col in fa:
            x, y = row_a.get(col, ""), row_b.get(col, "")
            if x == y:
                continue
            text_diff += 1
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError):
                if not first:
                    first = f"row {i + 2} col {col!r}: {x!r} vs {y!r} (text)"
                value_diff += 1
                continue
            delta = abs(fx - fy)
            if delta > 1e-12:
                value_diff += 1
                worst = max(worst, delta)
                if not first:
                    first = f"row {i + 2} col {col!r}: {fx!r} vs {fy!r} (Δ={delta:.3g})"
    if value_diff:
        return "CSV_VALUES", f"{value_diff} cell(s) differ, max |Δ|={worst:.3g}; first {first}"
    if text_diff:
        return "CSV_FORMAT", f"{text_diff} cell(s) differ only in text form"
    raw_a, raw_b = old.read_bytes(), new.read_bytes()
    if raw_a.replace(b"\r\n", b"\n") == raw_b.replace(b"\r\n", b"\n"):
        return "CSV_FORMAT", "same content, line endings/trailing whitespace differ"
    return "CSV_FORMAT", "same parsed content, bytes differ (quoting/escaping)"


def compare_npz(old: Path, new: Path) -> tuple[str, str]:
    import numpy as np

    with np.load(old) as za, np.load(new) as zb:
        ka, kb = sorted(za.files), sorted(zb.files)
        if ka != kb:
            return "NPZ_VALUES", f"keys differ: {set(ka) ^ set(kb)}"
        for key in ka:
            a, b = za[key], zb[key]
            if a.shape != b.shape:
                return "NPZ_VALUES", f"{key}: shape {a.shape} vs {b.shape}"
            if not np.array_equal(a, b, equal_nan=True):
                delta = float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
                return "NPZ_VALUES", f"{key}: values differ, max |Δ|={delta:.3g}"
    return "IDENTICAL", ""


def classify(old: Path, new: Path) -> tuple[str, str]:
    if not new.exists():
        return "ONLY_OLD", ""
    if sha256(old) == sha256(new):
        return "IDENTICAL", ""
    suffix = old.suffix.lower()
    if suffix == ".pdf":
        return "PDF", "vector figure (embeds a creation timestamp)"
    if suffix in (".log", ".out"):
        return "LOG", "run log"
    if suffix == ".json":
        return compare_json(old, new)
    if suffix == ".csv":
        return compare_csv(old, new)
    if suffix == ".npz":
        return compare_npz(old, new)
    if suffix in (".png",):
        return "IMAGE_DIFF", "raster figure differs (check visually)"
    return "OTHER_DIFF", ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", type=Path, default=ROOT / "outputs_old")
    ap.add_argument("--new", type=Path, default=ROOT / "outputs")
    ap.add_argument("--map", dest="map_path", type=Path, default=DEFAULT_MAP,
                    help="migration_map.json that pairs old directories with new ones")
    ap.add_argument("--md", type=Path, default=None, help="write a markdown report here")
    ap.add_argument("--quiet", action="store_true", help="only print the summary")
    args = ap.parse_args(argv)

    if not args.old.exists() or not args.new.exists():
        print(f"missing tree: {args.old} / {args.new}")
        return 1

    v1, v2_reloc = load_migration(args.map_path)
    pairs = build_pairing(args.old, args.new, v1, v2_reloc)
    results: list[tuple[str, str, str, str]] = []   # kind, old_rel, new_rel, detail
    seen_new: set[Path] = set()

    for old_path, new_path in sorted(pairs.items()):
        rel = old_path.relative_to(args.old).as_posix()
        if rel.split("/")[0] in IGNORED_TOP:
            continue
        seen_new.add(new_path.resolve())
        kind, detail = classify(old_path, new_path)
        new_rel = (new_path.relative_to(args.new).as_posix()
                   if new_path.exists() and args.new in new_path.parents else "(missing)")
        results.append((kind, rel, new_rel, detail))

    only_new = []
    for path in sorted(args.new.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(args.new).as_posix()
        if rel.split("/")[0] in IGNORED_TOP:
            continue
        if path.resolve() not in seen_new:
            only_new.append(rel)

    counts: dict[str, int] = {}
    for kind, *_ in results:
        counts[kind] = counts.get(kind, 0) + 1

    order = ["IDENTICAL", "JSON_CONFIG", "CSV_FORMAT", "PDF", "LOG", "ONLY_OLD",
             "IMAGE_DIFF", "OTHER_DIFF", "NPZ_VALUES", "JSON_VALUES", "CSV_VALUES"]
    print(f"old tree: {args.old}   new tree: {args.new}")
    print(f"paired files: {len(results)}   new-only files: {len(only_new)}")
    for kind in order:
        if counts.get(kind):
            print(f"  {kind:12s} {counts[kind]:4d}")
    for kind in counts:
        if kind not in order:
            print(f"  {kind:12s} {counts[kind]:4d}")

    needs_review = [r for r in results if r[0] in
                    ("JSON_VALUES", "CSV_VALUES", "NPZ_VALUES", "IMAGE_DIFF", "OTHER_DIFF")]
    if not args.quiet:
        for kind in ("CSV_VALUES", "JSON_VALUES", "NPZ_VALUES", "IMAGE_DIFF", "OTHER_DIFF"):
            rows = [r for r in results if r[0] == kind]
            if rows:
                print(f"\n[{kind}] {len(rows)} file(s) need review:")
                for _, old_rel, new_rel, detail in rows:
                    print(f"  {old_rel}\n      -> {new_rel}\n      {detail}")
        missing = [r for r in results if r[0] == "ONLY_OLD"]
        if missing:
            print(f"\n[ONLY_OLD] {len(missing)} file(s):")
            for _, old_rel, _, _ in missing:
                print(f"  {old_rel}")
        if only_new:
            print(f"\n[ONLY_NEW] {len(only_new)} file(s):")
            for rel in only_new:
                print(f"  {rel}")

    if args.md:
        lines = ["# outputs 对比报告", "",
                 f"- 旧树：`{args.old}`",
                 f"- 新树：`{args.new}`",
                 f"- 配对文件：{len(results)}；仅新树：{len(only_new)}", "",
                 "| 结论 | 文件数 |", "|---|---|"]
        for kind in order:
            if counts.get(kind):
                lines.append(f"| {kind} | {counts[kind]} |")
        lines += ["", "## 需要复核的差异", ""]
        if needs_review:
            lines += ["| 旧文件 | 新文件 | 差异 |", "|---|---|---|"]
            for kind, old_rel, new_rel, detail in needs_review:
                lines.append(f"| `{old_rel}` | `{new_rel}` | {kind}: {detail} |")
        else:
            lines.append("_无_")
        if only_new:
            lines += ["", "## 仅在当前树中", ""]
            lines += [f"- `{rel}`" for rel in only_new]
        args.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nwrote {args.md}")

    return 0 if not needs_review else 1


if __name__ == "__main__":
    sys.exit(main())
