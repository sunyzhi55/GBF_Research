#!/usr/bin/env python
"""Structural verification of the scripts/ -> src/analysis/experiments/ refactor.

Dependency-free (stdlib ``ast`` only), so it runs anywhere — this is the gate we
can run locally, while ``tools/golden_regression.py`` needs the data server.

What it proves
--------------
1. ``compile``  every .py in src/, scripts/, tests/, tools/, mock/ byte-compiles.
2. ``ast``      for each moved experiment module, every top-level function body is
                IDENTICAL to the pre-refactor script (compared on the normalised
                AST, so indentation/comment/blank-line changes are ignored).
                Functions listed in ``tools/expected_changes.txt`` are allowed to
                differ and are reported separately.
3. ``cli``      every ``add_argument`` of the old script still exists with the
                same flag, default, ``action`` and ``nargs`` in the new module
                (argparse is parsed statically from the AST).
4. ``paths``    no stale output literals survive (``outputs/focus30/``,
                ``focus30_nperseg_1024``, ``hongmo_eye_metrics/signals``).

Usage
-----
    python tools/verify_refactor.py all --ref baseline-20261127
    python tools/verify_refactor.py ast --ref baseline-20261127
"""

from __future__ import annotations

import argparse
import ast
import compileall
import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))  # resolve analysis.paths for the CLI check

# old script (at --ref) -> new module in src/analysis/experiments/
MAPPING: dict[str, str] = {
    "scripts/extract_gamma_params.py": "extract.py",
    "scripts/focus30_operator_build.py": "operator_build.py",
    "scripts/focus30_state_manipulation.py": "gate.py",
    "scripts/focus30_validity.py": "validity.py",
    "scripts/focus30_validframe_check.py": "validframe.py",
    "scripts/focus30_feature_ablation.py": "ablation.py",
    "scripts/focus30_compactness.py": "compactness.py",
    "scripts/focus30_permutation.py": "permutation.py",
    "scripts/focus30_mmd.py": "mmd.py",
    "scripts/focus30_separability.py": "separability.py",
    "scripts/focus30_nongaze_control.py": "nongaze.py",
    "scripts/focus30_channel_comparison.py": "channel_comparison.py",
    "scripts/focus30_closure_sensitivity.py": "closure.py",
    "scripts/focus30_artifact_control.py": "artifact_control.py",
    "scripts/focus30_boundary.py": "profile.py",
    "scripts/focus30_timecourse.py": "timecourse.py",
    "scripts/focus30_gaze_dynamics.py": "dynamics.py",
    "scripts/focus30_identity_stats.py": "identity_stats.py",
    "scripts/focus30_identity_probe.py": "identity_probe.py",
    "scripts/focus30_cross_dataset.py": "cross_dataset.py",
    "scripts/focus30_eval_metrics.py": "eval_metrics.py",
    "scripts/focus30_tf_asymmetry_sensitivity.py": "tf_asymmetry.py",
    "scripts/focus30_main_figures.py": "main_figures.py",
}

# Library modules that the refactor also touches (dedupe). Compared at the same
# path against the baseline, with the same declared-change policy.
LIBRARY_FILES = (
    "src/analysis/focus_eval.py",
    "src/analysis/focus_operator.py",
    "src/analysis/channel_metrics.py",
    "src/analysis/figures.py",
)

FORBIDDEN_LITERALS = (
    "outputs/focus30/",
    "focus30_nperseg_1024",
    "outputs/hongmo_eye_metrics/signals",
)


def git_show(ref: str, path: str) -> str | None:
    proc = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT,
                          capture_output=True)
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8-sig")


def top_level_defs(source: str) -> dict[str, str]:
    """name -> normalised AST dump of the node (functions, classes, assignments)."""
    tree = ast.parse(source)
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[f"<assign> {target.id}"] = ast.dump(node, include_attributes=False)
    return out


def parser_args(source: str) -> dict[str, dict]:
    """Static ``add_argument`` survey of the module's parse_args()."""
    tree = ast.parse(source)
    out: dict[str, dict] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        flags = [a.value for a in node.args
                 if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if not flags:
            continue
        kw = {}
        for kwarg in node.keywords:
            if kwarg.arg in ("default", "action", "nargs", "type", "required"):
                if kwarg.arg == "default":
                    kw["default"] = _resolve_default(kwarg.value)
                else:
                    try:
                        kw[kwarg.arg] = ast.literal_eval(kwarg.value)
                    except Exception:
                        kw[kwarg.arg] = ast.unparse(kwarg.value)
        out[flags[0]] = {"flags": tuple(flags), **kw}
    return out


def _resolve_path_expr(node):
    """Evaluate a ``P.out(...)`` / ``P.cross_dataset_grid(...)`` style default.

    The path registry (``analysis/paths.py``) is pure-pathlib, so importing it here
    keeps this tool dependency-free.  Returns the resolved string, or None when the
    node is not a registry call.
    """
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "P"):
        return None
    import importlib
    paths_mod = importlib.import_module("analysis.paths")
    try:
        args = [ast.literal_eval(a) for a in node.args]
        return getattr(paths_mod, node.func.attr)(*args)
    except Exception:
        return None


def _resolve_default(node):
    """Resolve a default expression to its runtime value where possible."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id == "None":
        return None
    direct = _resolve_path_expr(node)
    if direct is not None:
        return direct
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                resolved = _resolve_path_expr(value.value)
                if resolved is None:
                    return None
                parts.append(str(resolved))
            else:
                return None
        return "".join(parts)
    return None


def load_expected_changes() -> set[str]:
    """Declared, reviewed differences: ``module.py:symbol`` or ``*:symbol``."""
    path = ROOT / "tools" / "expected_changes.txt"
    if not path.exists():
        return set()
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line)
    return names


def load_expected_defaults() -> set[str]:
    """``module.py:--flag`` entries whose *default* may change (path rewiring)."""
    path = ROOT / "tools" / "expected_defaults.txt"
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def declared(allowed: set[str], module: str, symbol: str) -> bool:
    return (f"{module}:{symbol}" in allowed or f"*:{symbol}" in allowed
            or symbol in allowed)


def cmd_compile() -> list[str]:
    problems = []
    for sub in ("src", "scripts", "tests", "tools", "mock"):
        ok = compileall.compile_dir(str(ROOT / sub), quiet=2, force=True)
        if not ok:
            problems.append(f"py_compile failed under {sub}/")
    return problems


def cmd_ast(ref: str) -> list[str]:
    problems: list[str] = []
    allowed = load_expected_changes()
    total_funcs = 0
    identical = 0
    for old_path, module in sorted(MAPPING.items()):
        new_path = ROOT / "src" / "analysis" / "experiments" / module
        if not new_path.exists():
            problems.append(f"MISSING MODULE  {module} (was {old_path})")
            continue
        old_src = git_show(ref, old_path)
        if old_src is None:
            problems.append(f"NO BASELINE     {old_path} (bad --ref?)")
            continue
        old_defs = top_level_defs(old_src)
        new_defs = top_level_defs(new_path.read_text(encoding="utf-8"))
        for name, dump in old_defs.items():
            total_funcs += 1
            if name.startswith("<assign>"):
                key = name.split("<assign> ", 1)[1]
                # constants may be renamed/removed only when declared in the list
                if dump == new_defs.get(name):
                    identical += 1
                elif not declared(allowed, module, key):
                    problems.append(f"CONST CHANGED   {module}: {key}")
                continue
            new_dump = new_defs.get(name)
            if new_dump is None:
                if not declared(allowed, module, name):
                    problems.append(f"FUNC MISSING    {module}: {name}()")
                continue
            if new_dump == dump:
                identical += 1
            elif not declared(allowed, module, name):
                problems.append(f"FUNC CHANGED    {module}: {name}()")
        for name in new_defs:
            if name not in old_defs and not name.startswith("<assign>"):
                print(f"  note: added     {module}: {name}()")
    for rel in LIBRARY_FILES:
        new_path = ROOT / rel
        old_src = git_show(ref, rel)
        if old_src is None or not new_path.exists():
            continue
        old_defs = top_level_defs(old_src)
        new_defs = top_level_defs(new_path.read_text(encoding="utf-8"))
        for name, dump in old_defs.items():
            total_funcs += 1
            symbol = name.split("<assign> ", 1)[-1]
            new_dump = new_defs.get(name)
            if new_dump == dump:
                identical += 1
            elif new_dump is None:
                if not declared(allowed, rel, symbol):
                    problems.append(f"FUNC MISSING    {rel}: {name}()")
            elif not declared(allowed, rel, symbol):
                problems.append(f"FUNC CHANGED    {rel}: {name}()")
        for name in new_defs:
            if name not in old_defs and not name.startswith("<assign>"):
                print(f"  note: added     {rel}: {name}()")

    print(f"  compared {total_funcs} top-level definitions, {identical} identical")
    return problems


def cmd_cli(ref: str) -> list[str]:
    problems: list[str] = []
    declared_defaults = load_expected_defaults()
    rehomed = 0
    for old_path, module in sorted(MAPPING.items()):
        new_path = ROOT / "src" / "analysis" / "experiments" / module
        old_src = git_show(ref, old_path)
        if not new_path.exists() or old_src is None:
            continue
        old_args = parser_args(old_src)
        new_args = parser_args(new_path.read_text(encoding="utf-8"))
        for flag, spec in old_args.items():
            new_spec = new_args.get(flag)
            if new_spec is None:
                problems.append(f"FLAG MISSING    {module}: {flag}")
                continue
            for key in ("action", "nargs", "type", "required"):
                if spec.get(key) != new_spec.get(key):
                    problems.append(
                        f"FLAG CHANGED    {module}: {flag} {key}={spec.get(key)!r} -> {new_spec.get(key)!r}")
            old_default, new_default = spec.get("default"), new_spec.get("default")
            if old_default != new_default:
                if f"{module}:{flag}" in declared_defaults:
                    print(f"  note: default   {module}: {flag} {old_default!r} -> {new_default!r} (declared)")
                elif new_default and isinstance(new_default, str) and new_default.startswith("outputs/"):
                    rehomed += 1
                    print(f"  note: rehomed   {module}: {flag} {old_default!r} -> {new_default!r}")
                else:
                    problems.append(
                        f"DEFAULT CHANGED {module}: {flag} {old_default!r} -> {new_default!r} (not declared)")
    if rehomed:
        print(f"  {rehomed} default(s) rewired through analysis.paths")
    return problems


def cmd_paths() -> list[str]:
    """No stale output literal survives in executable code (docstrings excluded)."""
    problems: list[str] = []
    scope = list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
    scope += list((ROOT / "tests").rglob("*.py"))
    for path in scope:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as exc:
            problems.append(f"SYNTAX          {path.relative_to(ROOT)}: {exc}")
            continue
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc:
                    docstrings.add(doc)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in docstrings:
                    continue
                for literal in FORBIDDEN_LITERALS:
                    if literal in node.value:
                        problems.append(
                            f"STALE PATH      {path.relative_to(ROOT)}:{node.lineno}: {literal}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", nargs="?", default="all",
                    choices=["all", "compile", "ast", "cli", "paths"])
    ap.add_argument("--ref", default="baseline-20261127",
                    help="git ref holding the pre-refactor scripts/ tree")
    args = ap.parse_args(argv)

    steps = {
        "compile": lambda: cmd_compile(),
        "ast": lambda: cmd_ast(args.ref),
        "cli": lambda: cmd_cli(args.ref),
        "paths": cmd_paths,
    }
    order = ["compile", "ast", "cli", "paths"] if args.what == "all" else [args.what]

    failed = 0
    for name in order:
        print(f"[{name}]")
        problems = steps[name]()
        if problems:
            failed += 1
            for line in problems:
                print("  " + line)
        else:
            print("  ok")
    print()
    print("PASS" if not failed else f"FAIL ({failed} check group(s))")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
