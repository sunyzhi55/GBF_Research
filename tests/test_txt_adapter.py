"""Unit tests for the plain-text (all_errors.txt) format adapter.

Run:  pytest tests/test_txt_adapter.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis.gamma_window import fit_windows_for_drift  # noqa: E402
from analysis.txt_adapter import (  # noqa: E402
    discover_error_txt_sequences,
    parse_txt_dir_name,
    read_error_series,
)


def test_parse_txt_dir_name():
    assert parse_txt_dir_name("01_easy_alert") == ("01", "easy", "alert")
    assert parse_txt_dir_name("03_hard_sleepy") == ("03", "hard", "fatigue")
    assert parse_txt_dir_name("07_easy_sleep") == ("07", "easy", "fatigue")
    # subject ids containing underscores still parse via the trailing anchor
    assert parse_txt_dir_name("S_12_easy_alert") == ("S_12", "easy", "alert")
    assert parse_txt_dir_name("01_easy_distracted") is None
    assert parse_txt_dir_name("random_folder") is None


def _make_tmp_dir() -> Path:
    """Sandbox-safe tmp dir (pytest tmp_path may be unwritable here)."""
    d = Path(__file__).resolve().parent.parent / "outputs" / "_test_tmp" / "txt_adapter"
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_read_error_series_lenient():
    d = _make_tmp_dir() / "lenient"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "all_errors.txt"
    f.write_text("1.5\n2.0\n\nnot_a_number\n12 34\n3e1\n-0.5\n", encoding="utf-8")
    read = read_error_series(f)
    # "12 34" is parsed by its first token
    assert read.values.tolist() == [1.5, 2.0, 12.0, 30.0, -0.5]
    assert read.n_lines == 6  # blank line skipped, not counted
    assert read.n_dropped_lines == 1
    assert read.n_multitoken_lines == 1


def test_discover_ignores_decoy_files():
    root = _make_tmp_dir() / "mock"
    root.mkdir(parents=True, exist_ok=True)
    for name in ("01_easy_alert", "01_easy_sleepy", "01_hard_alert", "01_hard_sleepy"):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "all_errors.txt").write_text("1\n2\n3\n", encoding="utf-8")
        (d / "calibrated_results.txt").write_text("decoy\n", encoding="utf-8")
        (d / "average_error.txt").write_text("decoy\n", encoding="utf-8")
    (root / "weird_dir").mkdir(exist_ok=True)
    (root / "weird_dir" / "all_errors.txt").write_text("1\n", encoding="utf-8")
    (root / "02_easy_alert_nofile").mkdir(exist_ok=True)  # missing all_errors.txt -> skipped

    seqs = discover_error_txt_sequences(root)
    assert len(seqs) == 4
    assert [s.subject_id for s in seqs] == ["01"] * 4
    assert {s.state for s in seqs} == {"alert", "fatigue"}
    assert {s.task_type for s in seqs} == {"easy", "hard"}


def test_fit_windows_for_drift_matches_jsonl_schema():
    rng = np.random.default_rng(0)
    drift = rng.gamma(3.0, 5.0, size=1400)
    recs = fit_windows_for_drift(
        drift, subject_id="01", task_type="easy", state="alert", seq_name="01_easy_alert",
        window_size=256, stride=128,
    )
    assert len(recs) == 9  # (1400-256)//128 + 1 = 9 windows
    r = recs[0].to_dict()
    for key in ("subject_id", "task_type", "state", "window_idx", "k_hat", "theta_hat",
                "ks_stat", "ks_p", "mean_dev", "n_frames"):
        assert key in r
    assert recs[0].subject_id == "01"
    assert recs[0].state == "alert"
    assert all(np.isfinite(x.k_hat) for x in recs)


def test_per_sample_norm_changes_theta_not_shape_direction():
    rng = np.random.default_rng(1)
    raw = rng.gamma(3.0, 40.0, size=2000)
    norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)
    recs_raw = fit_windows_for_drift(raw, "s", "easy", "alert", "f", window_size=256, stride=128)
    recs_norm = fit_windows_for_drift(norm, "s", "easy", "alert", "f", window_size=256, stride=128)
    assert np.median([r.theta_hat for r in recs_raw]) > 1.0  # px scale
    assert np.median([r.theta_hat for r in recs_norm]) < 1.0  # [0,1] scale
