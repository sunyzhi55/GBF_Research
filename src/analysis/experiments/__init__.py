"""Experiment implementations of the GBF pipeline.

Each module here is one experiment of the paper's evidence chain.  They used to
be 23 flat scripts under ``scripts/``; they are now imported through the single
entry point ``scripts/gbf.py`` (or ``python -m analysis.experiments.<module>``).

Contract for every module
-------------------------
* ``parse_args() -> argparse.Namespace`` — unchanged flag names/defaults from the
  pre-refactor scripts, so the numbers and the ``config`` blocks of the
  ``*_summary.json`` artefacts stay identical.
* ``main() -> None`` — reads ``sys.argv`` (the dispatcher rewrites it), prints a
  human-readable log and writes the artefacts under ``outputs/``.
* ``if __name__ == "__main__": main()`` — direct execution keeps working.

Nothing in this package computes statistics itself: the estimators live in
``analysis.*`` (``focus_operator`` / ``focus_eval`` / ``focus_mmd`` / ...), which
is what makes them unit-testable without data.
"""

from __future__ import annotations

import importlib
import sys

# command -> (module in this package, one-line help)
COMMANDS: dict[str, tuple[str, str]] = {
    # ── ⓪ pipeline front-end ────────────────────────────────────────────
    "extract": ("extract", "JSONL -> gamma params table + frame deviations (+ facial PCA)"),
    "build": ("operator_build", "materialise the frozen operator feature tables (n19 + n20)"),
    # ── ① gate ──────────────────────────────────────────────────────────
    "gate": ("gate", "state-manipulation gate -> included_subjects.csv (n=19)"),
    # ── claims ──────────────────────────────────────────────────────────
    "validity": ("validity", "measurement validity: valid-frame ratio / split-half / RMSE proxy"),
    "validframe": ("validframe", "local closed-eye valid-frame check (no raw JSONL needed)"),
    "ablate": ("ablation", "feature ablation + LOSO (discriminability, primary evidence)"),
    "compactness": ("compactness", "Fisher / silhouette / LOSO-centroid compactness + permutation p"),
    "permutation": ("permutation", "within-subject label permutation (direction + group p)"),
    "separability": ("separability", "subject-level 2-D confidence-ellipse separation (GBF vs facial)"),
    "mmd": ("mmd", "distribution-level MMD (deviation / GBF / facial representations)"),
    "cross": ("cross_dataset", "GAIPAT cross-dataset replication at one window grid"),
    "eval": ("eval_metrics", "protocol check + confusion matrix + macro/cluster bootstrap CI + pass lines"),
    # ── controls ────────────────────────────────────────────────────────
    "nongaze": ("nongaze", "non-gaze (facial appearance) negative control, frozen RBF pipeline"),
    "channels": ("channels", "GBF / facial / eye LOSO + direction + compactness on matched grids"),
    "closure": ("closure", "per-window no-eye-closure sensitivity (4 variants)"),
    "artifacts": ("artifact_control", "blink / PERCLOS / closure artefact control"),
    # ── boundary ────────────────────────────────────────────────────────
    "profile": ("profile", "per-subject failure profile + boundary statement"),
    "timecourse": ("timecourse", "within-segment sigma time course"),
    "dynamics": ("dynamics", "gaze dynamics (velocity / fixation / switch) + LOSO increment"),
    "identity": ("identity_stats", "identity-confound statistics (paired + mixed model)"),
    "identity-probe": ("identity_probe", "identity decoder (within-subject blocked k-fold, purged)"),
    # ── sensitivity / figures ───────────────────────────────────────────
    "tf": ("tf_asymmetry", "TF-calibration asymmetry sensitivity (before vs after)"),
    "figures": ("main_figures", "the main paper figures (fig1 / fig3 / fig4)"),
}

# Pre-refactor script names still resolve, so old command lines keep working
# during the transition (parsed by humans and by archived run logs).
ALIASES: dict[str, str] = {
    "focus30_feature_ablation": "ablate",
    "focus30_compactness": "compactness",
    "focus30_permutation": "permutation",
    "focus30_mmd": "mmd",
    "focus30_separability": "separability",
    "focus30_cross_dataset": "cross",
    "focus30_eval_metrics": "eval",
    "focus30_nongaze_control": "nongaze",
    "focus30_channel_comparison": "channels",
    "focus30_closure_sensitivity": "closure",
    "focus30_artifact_control": "artifacts",
    "focus30_boundary": "profile",
    "focus30_timecourse": "timecourse",
    "focus30_gaze_dynamics": "dynamics",
    "focus30_identity_stats": "identity",
    "focus30_identity_probe": "identity-probe",
    "focus30_tf_asymmetry_sensitivity": "tf",
    "focus30_main_figures": "figures",
    "focus30_operator_build": "build",
    "focus30_state_manipulation": "gate",
    "focus30_validity": "validity",
    "focus30_validframe_check": "validframe",
    "extract_gamma_params": "extract",
}
for _cmd, (_module, _help) in COMMANDS.items():
    ALIASES.setdefault(_module, _cmd)


def _resolve(name: str) -> str:
    key = name.strip().lower()
    if key in COMMANDS:
        return key
    if key in ALIASES:
        return ALIASES[key]
    raise SystemExit(f"unknown command {name!r}; run 'python scripts/gbf.py --list'")


def usage() -> str:
    width = max(len(c) for c in COMMANDS)
    lines = [
        "GBF pipeline — one entry point for every experiment.",
        "",
        "  python scripts/gbf.py <command> [options]        (each command takes --help)",
        "  python scripts/gbf.py --list",
        "",
        "commands:",
    ]
    lines += [f"  {cmd:<{width}}  {help_text}" for cmd, (_m, help_text) in COMMANDS.items()]
    lines += ["", "Every command keeps the flags/defaults of its pre-refactor script, so "
                  "outputs stay reproducible."]
    return "\n".join(lines)


def dispatch(argv: list[str]) -> int:
    """Run one experiment module with ``argv`` rewritten to look like its own CLI."""
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if argv[0] in ("--list", "list"):
        print(usage())
        return 0
    command = _resolve(argv[0])
    module_name, _help = COMMANDS[command]
    module = importlib.import_module(f"{__name__}.{module_name}")
    # The experiment modules call parse_args() with no argument, i.e. they read
    # sys.argv — so the dispatcher hands them their own argv slice.
    sys.argv = [f"gbf.py {command}"] + list(argv[1:])
    result = module.main()
    return 0 if result is None else int(result)
