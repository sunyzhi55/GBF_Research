"""Guard the extraction file-name contract (the 2026-11-28 server failure).

The writer (``experiments/extract.py``) and every reader (``build``, ``timecourse``,
``closure``, ``validframe``, ``eval``, ``identity``, ``channels``, ``separability``,
``mmd``) must agree on ``<results-dir>/<main_|before_><name>``.  On 20261128 they
did not — the writer used the bare kind (``main``) while the readers used
``main_``, so the extraction artefacts landed as ``maingamma_params_table.csv``
and 20 downstream stages failed.  These tests pin the contract so it cannot drift
again without a red test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis import paths as P  # noqa: E402


def test_prefixes_are_underscore_suffixed():
    assert P.extraction_prefix("main") == "main_"
    assert P.extraction_prefix("before") == "before_"
    for kind, prefix in P.EXTRACTION_PREFIXES.items():
        assert prefix.endswith("_"), f"{kind}: prefix must end with '_'"
        assert prefix != kind, f"{kind}: prefix must differ from the kind itself"


def test_extraction_path_and_file_agree():
    for kind in ("main", "before"):
        default = P.extraction_path(kind, "gamma_params_table.csv")
        explicit = P.extraction_file(P.DIRS["extraction"], kind, "gamma_params_table.csv")
        assert default == explicit, (default, explicit)
        assert default.name.startswith(P.extraction_prefix(kind))


def test_extraction_file_honours_results_dir():
    custom = "some/other/extraction"
    assert P.extraction_file(custom, "before", "frame_deviations.npz") == \
        Path(custom) / "before_frame_deviations.npz"
    assert P.extraction_path("main", "x.csv") == Path(P.DIRS["extraction"]) / "main_x.csv"


def test_unknown_kind_is_loud():
    with pytest.raises(KeyError):
        P.extraction_prefix("n19")


def test_extract_writer_uses_the_shared_prefix():
    """Static guard: extract.py must not concatenate the bare kind into a filename."""
    src = (_root / "src" / "analysis" / "experiments" / "extract.py").read_text(encoding="utf-8")
    assert "P.extraction_prefix(prefix)" in src
    for name in ("gamma_params_table.csv", "gamma_params_aggregated.csv",
                 "facial_pca_window_features.csv", "frame_deviations.npz",
                 "extraction_summary.json"):
        assert f'{{prefix}}{name}' not in src, f"extract.py still builds {{{prefix}}}{name}"
        assert f'{{fprefix}}{name}' in src, f"extract.py does not write the prefixed {name}"


def test_readers_use_the_shared_helper():
    """Static guard: no reader may rebuild the extraction filename by hand."""
    exp = _root / "src" / "analysis" / "experiments"
    offenders = []
    for path in exp.glob("*.py"):
        if path.name == "extract.py":
            continue
        text = path.read_text(encoding="utf-8")
        for needle in ('"frame_deviations.npz"', "'frame_deviations.npz'",
                       '"gamma_params_table.csv"'):
            for line in text.splitlines():
                if needle in line and "extraction_file" not in line and "extraction_path" not in line \
                        and not line.lstrip().startswith("#") and '"""' not in line \
                        and "default=" not in line and "help=" not in line:
                    offenders.append(f"{path.name}: {line.strip()}")
    assert not offenders, "manual extraction path(s):\n" + "\n".join(offenders)


# ── run_all stage wiring (20261128 second failure: double filename prefix) ──

def test_run_all_out_prefixes_are_single_tokens():
    """Every --out-prefix in run_all must be a clean prefix (trailing '_')."""
    import re
    src = (_root / "scripts" / "run_all.sh").read_text(encoding="utf-8")
    prefixes = re.findall(r"--out-prefix\s+(\S+)", src)
    assert prefixes, "run_all.sh no longer passes --out-prefix?"
    for pref in prefixes:
        assert pref.endswith("_"), f"{pref!r}: prefixes must end with '_'"
        assert not pref.endswith("operator_"), (
            f"{pref!r} duplicates the file stem 'operator_features_*.csv' "
            "(would produce *_operator_operator_features_*.csv)")
    assert "tf_before_operator_operator" not in src


def test_run_all_before_chain_writer_matches_reader():
    """The pre-calibration chain: build writes, ablation reads, tf consumes."""
    src = (_root / "scripts" / "run_all.sh").read_text(encoding="utf-8")
    assert "--out-prefix tf_before_ --output-dir" in src          # build + ablate writer
    assert "tf_before_operator_features_n19.csv" in src           # ablation reader
    assert "tf_before_ablation_loso.csv" in src                   # tf reader


def test_operator_build_rejects_duplicate_prefix():
    """operator_build grew a guard so this name bug cannot return silently."""
    src = (_root / "src" / "analysis" / "experiments" / "operator_build.py").read_text(
        encoding="utf-8")
    assert "duplicates the file stem" in src
    assert 'endswith("operator_")' in src
