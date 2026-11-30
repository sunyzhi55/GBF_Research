"""Synthetic tests for the TF-asymmetry sensitivity script and the
deviation_field override in compute_gbf_features (skip+count, no fallback).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis.experiments import tf_asymmetry as tf  # noqa: E402
from data.features import compute_gbf_features  # noqa: E402


def _gamma_table(path, delta=30.0, n_subj=6):
    rows = []
    for i in range(1, n_subj + 1):
        for state, base in [("alert", 100.0), ("fatigue", 100.0 + delta)]:
            for w in range(10):
                rows.append({"subject_id": f"{i:02d}", "task_type": "easy", "state": state,
                             "window_idx": w, "window_start": 128 * w, "std_dev": base + w})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_state_effect_positive(tmp_path):
    p = tmp_path / "gamma.csv"
    _gamma_table(p, delta=30.0)
    eff = tf.state_effect(str(p), None)
    assert eff["n_positive"] == eff["n_subjects"] == 6
    assert eff["delta_sigma_median_px"] > 0
    assert eff["wilcoxon_p_one_sided"] < 0.05


def test_state_effect_null(tmp_path):
    p = tmp_path / "gamma.csv"
    _gamma_table(p, delta=0.0)
    eff = tf.state_effect(str(p), None)
    assert eff["delta_sigma_median_px"] == 0.0


def test_keep_set_filters(tmp_path):
    p = tmp_path / "gamma.csv"
    _gamma_table(p, delta=30.0, n_subj=6)
    eff = tf.state_effect(str(p), {"01", "02", "03"})
    assert eff["n_subjects"] == 3


def test_deviation_field_skip_and_count_no_fallback():
    records = [
        {"deviation_px_before_calibrate": 10.0, "deviation_px_after_calibrate": 1.0},
        {"deviation_px_after_calibrate": 2.0},  # before missing -> skipped, NOT fallen back
        {"deviation_px_before_calibrate": 20.0, "deviation_px_after_calibrate": 3.0},
    ]
    stats = {}
    chan = compute_gbf_features(records, "easy", deviation_field="deviation_px_before_calibrate",
                                stats=stats)
    assert chan.shape[0] == 2
    assert list(chan[:, 0]) == [10.0, 20.0]
    assert stats["missing_deviation_frames"] == 1


def test_deviation_field_default_unchanged():
    records = [{"deviation_px_after_calibrate": 5.0}]
    chan = compute_gbf_features(records, "easy")
    assert chan[0, 0] == 5.0