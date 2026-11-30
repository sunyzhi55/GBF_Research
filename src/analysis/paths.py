"""Canonical ``outputs/`` layout — the single place a product path is spelled out.

Design rule (2026-11-28 revision): **one folder per result family, not per run
configuration.** Variation along the axes (dataset / window grid / sample size /
mode / channel / unit / convention) is expressed by a *column or filename prefix
inside the folder*, never by a new sub-directory. That keeps the tree at 13
folders while every historical result is still on disk.

    outputs/
    ├── extraction/        main_* / before_* : gamma table, npz, facial PCA, summary
    ├── operator/          operator feature tables (n19 + n20)
    ├── gate/              state-manipulation gate -> included_subjects.csv
    ├── validity/          full_* / local_* : valid-frame + split-half + RMSE proxy
    ├── discriminability/  every LOSO / compactness / permutation / confusion table
    ├── separability/      2-D confidence-ellipse metrics + figures (all conventions)
    ├── mmd/               distribution-level MMD (all channels / representations)
    ├── cross_dataset/     GAIPAT, prefixed by grid (w128_s64, w256_s128, ...)
    ├── controls/          nongaze_* / closure_* / artifact_*
    ├── boundary/          profile_* / timecourse_* / dynamics_* / identity_*
    ├── sensitivity/       tf_* (before-calibration chain)
    ├── figures/           the four main paper figures (+ checkpoint diagnostics)
    └── reports/           experiment report, run logs, comparison reports

``DIRS`` values are the only product-path literals in the code base; every
experiment's ``--output-dir`` default comes from :func:`out`, and ``run_all.sh``
reads the same registry, so the shell and Python cannot drift.

Paths are returned POSIX-style (``a/b/c``) on every OS, so the ``config`` block of
``*_summary.json`` is identical between Windows and the Linux server.
"""

from __future__ import annotations

from pathlib import Path

ROOT = "outputs"

#: name -> directory (relative to the repository root, POSIX separators)
DIRS: dict[str, str] = {
    # ── 0. inputs to everything else ────────────────────────────────────────
    "extraction": "outputs/extraction",
    "operator": "outputs/operator",
    "gate": "outputs/gate",
    # ── measurement ─────────────────────────────────────────────────────────
    "validity": "outputs/validity",
    # ── claims ──────────────────────────────────────────────────────────────
    "discriminability": "outputs/discriminability",
    "separability": "outputs/separability",
    "mmd": "outputs/mmd",
    "cross_dataset": "outputs/cross_dataset",
    # ── controls / boundary / sensitivity ───────────────────────────────────
    "controls": "outputs/controls",
    "boundary": "outputs/boundary",
    "sensitivity": "outputs/sensitivity",
    # ── deliverables ────────────────────────────────────────────────────────
    "figures": "outputs/figures",
    "reports": "outputs/reports",
}

#: GAIPAT window grids: grid tag (also the filename prefix) -> (window, stride)
GAIPAT_GRIDS: dict[str, tuple[int, int]] = {
    "w128_s64": (128, 64),
    "w256_s128": (256, 128),
    "w256_s256": (256, 256),
    "w128_s128": (128, 128),
}

#: FatigueGuard window grids used by the window-sensitivity battery
FG_GRIDS: tuple[tuple[int, int], ...] = ((128, 64), (256, 128), (512, 256),
                                        (128, 128), (256, 256), (512, 512))

#: extraction file prefixes (one flat folder, two runs side by side)
EXTRACTION_PREFIXES: dict[str, str] = {"main": "main_", "before": "before_"}


def out(name: str) -> str:
    """POSIX path of a named output directory (argparse-default friendly)."""
    return DIRS[name]


def rel(name: str) -> str:
    """``out(name)`` relative to the outputs root (for ``--base``-style flags)."""
    return DIRS[name].split("/", 1)[1]


def cross_dataset_file(grid: str, stem: str) -> str:
    """``outputs/cross_dataset/<grid>_<stem>`` for one GAIPAT window grid."""
    if grid not in GAIPAT_GRIDS:
        raise KeyError(f"unknown GAIPAT grid {grid!r}; known: {sorted(GAIPAT_GRIDS)}")
    return f"{DIRS['cross_dataset']}/{grid}_{stem}"


def grid_tag(grid: str) -> str:
    """Accept ``"w256_s128"`` or ``"256:128"`` / ``"256_128"`` -> ``"w256_s128"``."""
    if grid in GAIPAT_GRIDS:
        return grid
    digits = grid.replace(":", "_").replace("w", "").replace("s", "")
    parts = [p for p in digits.replace("-", "_").split("_") if p]
    if len(parts) >= 2:
        tag = f"w{int(parts[0])}_s{int(parts[1])}"
        if tag in GAIPAT_GRIDS:
            return tag
    raise KeyError(f"cannot derive a GAIPAT grid tag from {grid!r}")


def extraction_prefix(kind: str) -> str:
    """Filename prefix for one extraction run ('main' -> 'main_')."""
    if kind not in EXTRACTION_PREFIXES:
        raise KeyError(f"unknown extraction kind {kind!r}; known: {sorted(EXTRACTION_PREFIXES)}")
    return EXTRACTION_PREFIXES[kind]


def extraction_path(kind: str, filename: str) -> Path:
    """Default extraction folder + prefixed filename (``outputs/extraction/main_<name>``)."""
    return Path(DIRS["extraction"]) / f"{extraction_prefix(kind)}{filename}"


def extraction_file(results_dir: str | Path, kind: str, filename: str) -> Path:
    """Same file inside an explicit ``--results-dir`` (honours the CLI flag).

    Every reader of the extraction artefacts must go through this helper: the
    prefix is defined in exactly one place, so the writer and the readers cannot
    disagree about the file name (a mismatch there breaks 20 downstream stages).
    """
    return Path(results_dir) / f"{extraction_prefix(kind)}{filename}"


def extraction_listing(results_dir: str | Path) -> str:
    """Short listing of a directory, for actionable 'file not found' messages."""
    d = Path(results_dir)
    if not d.is_dir():
        return f"{d} (does not exist)"
    names = sorted(p.name for p in d.iterdir() if p.is_file())
    return f"{d} contains: " + (", ".join(names[:12]) + (" …" if len(names) > 12 else "")) if names else f"{d} is empty"


def as_path(name: str) -> Path:
    """``out(name)`` as a :class:`Path` (POSIX string keeps Windows/Linux equal)."""
    return Path(DIRS[name])
