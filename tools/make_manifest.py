#!/usr/bin/env python
"""Regenerate ``outputs/MANIFEST.json`` — what each output directory is and how it is made.

The mapping directory -> (producer command, one-line purpose) is declared here once;
directory names come from ``analysis/paths.py`` so the manifest cannot drift from the
layout the experiments write to.

    python tools/make_manifest.py            # write outputs/MANIFEST.json
    python tools/make_manifest.py --check     # fail if the manifest is stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import paths  # noqa: E402

OUTPUTS = ROOT / "outputs"
MANIFEST = OUTPUTS / "MANIFEST.json"

#: path name in analysis.paths -> (gbf command, what the directory answers)
PRODUCERS: dict[str, tuple[str, str]] = {
    "extraction": ("extract", "gamma table + per-frame deviation series; main_ frozen chain, before_ pre-TF-calibration"),
    "operator": ("build", "frozen operator feature tables (n19 main + n20 sensitivity)"),
    "gate": ("gate", "state-manipulation gate; included_subjects.csv defines the n=19 sample"),
    "validity": ("validity / validframe", "measurement validity (full_*) and the local closed-eye check (local_*)"),
    "discriminability": ("ablate / compactness / permutation / eval / channels", "every LOSO, compactness, permutation, confusion-matrix and channel-geometry table (n20_ = sensitivity, tf_before_ = pre-calibration chain)"),
    "separability": ("separability", "2-D confidence ellipses: every channel, mode, unit and convention (legacy_* = pre-consolidation tables)"),
    "mmd": ("mmd --channels ...", "distribution-level MMD for representations and channels (legacy_* = pre-consolidation tables)"),
    "cross_dataset": ("cross", "GAIPAT replication, one filename prefix per window grid"),
    "controls": ("nongaze / closure / artifacts", "non-gaze negative control, closure sensitivity, artefact control"),
    "boundary": ("profile / timecourse / dynamics / identity / identity-probe", "per-subject boundary, time course, gaze dynamics, identity confound + probe"),
    "sensitivity": ("tf", "TF-calibration asymmetry: tf_before_* chain plus the tf_asymmetry_* summary"),
    "figures": ("figures / extract", "the main paper figures plus the extraction checkpoint histograms"),
    "reports": ("(manual)", "experiment report and server run logs"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build() -> dict:
    # outputs-relative dir -> layout name; subdirectories inherit their parent's
    by_path = {paths.rel(name): name for name in paths.DIRS}
    for grid in paths.GAIPAT_GRIDS:
        by_path[paths.DIRS["cross_dataset"].split("/", 1)[1] + "/" + grid] = "cross_dataset"

    def owner(directory: str) -> str | None:
        best, best_len = None, -1
        for rel, name in by_path.items():
            if (directory == rel or directory.startswith(rel + "/")) and len(rel) > best_len:
                best, best_len = name, len(rel)
        return best

    groups: dict[str, dict] = {}
    for path in sorted(p for p in OUTPUTS.rglob("*") if p.is_file()):
        rel = path.relative_to(OUTPUTS).as_posix()
        if rel.startswith("_baseline/") or rel == "MANIFEST.json":
            continue
        directory = path.parent.relative_to(OUTPUTS).as_posix()
        if directory == ".":
            directory = ""
        group = groups.setdefault(directory, {"files": [], "bytes": 0})
        group["files"].append(rel)
        group["bytes"] += path.stat().st_size

    out: dict = {
        "generated_by": "tools/make_manifest.py",
        "layout_source": "src/analysis/paths.py",
        "note": ("outputs/ is not tracked by git; content integrity is pinned by "
                 "outputs/_baseline/SHA256.txt and the paper numbers by "
                 "outputs/_baseline/HEADLINES.json (see tools/regress.py)."),
        "groups": {},
    }
    for directory in sorted(groups):
        if directory == "":
            command, purpose = ("(manual)", "tree-level notes (MIGRATION.md) and this manifest")
        else:
            name = owner(directory)
            command, purpose = PRODUCERS.get(name, ("(unmapped)", ""))
        record = {
            "producer": f"python scripts/gbf.py {command}" if command.startswith(
                ("extract", "build", "gate", "validity", "validframe", "ablate",
                 "compactness", "permutation", "separability", "mmd", "cross", "eval",
                 "nongaze", "channels", "closure", "artifacts", "profile", "timecourse",
                 "dynamics", "identity", "tf", "figures")) else command,
            "purpose": purpose,
            "n_files": len(groups[directory]["files"]),
            "bytes": groups[directory]["bytes"],
            "files": sorted(groups[directory]["files"]),
        }
        out["groups"][directory] = record
    out["totals"] = {
        "directories": len(groups),
        "files": sum(g["n_files"] for g in out["groups"].values()),
        "bytes": sum(g["bytes"] for g in out["groups"].values()),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail when the manifest is stale")
    args = ap.parse_args(argv)

    data = build()
    text = json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    if args.check:
        current = MANIFEST.read_text(encoding="utf-8") if MANIFEST.exists() else ""
        if current != text:
            print("MANIFEST.json is stale - run: python tools/make_manifest.py")
            return 1
        print(f"manifest ok: {data['totals']['files']} files in "
              f"{data['totals']['directories']} directories")
        return 0
    MANIFEST.write_text(text, encoding="utf-8")
    print(f"wrote {MANIFEST.relative_to(ROOT)}: {data['totals']['files']} files, "
          f"{data['totals']['bytes']/1e6:.1f} MB, {data['totals']['directories']} directories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
