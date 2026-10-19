"""Unit tests for the subject-level compactness permutation and the completed
ablation grid (focus_operator.ablation_subsets)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis import focus_compactness as fc  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402


def _data(separated: bool):
    """6 subjects x 2 states x 20 windows; feature 0 differs by state when separated."""
    rng = np.random.default_rng(0)
    rows, ys, subs = [], [], []
    for subj in range(6):
        for state in (0, 1):
            shift = (5.0 if state == 1 else 0.0) if separated else rng.choice([-1.0, 1.0])
            rows.append(rng.normal(shift, 1.0, size=(20, 2)))
            ys.append(np.full(20, state))
            subs.append(np.full(20, str(subj)))
    return np.vstack(rows), np.concatenate(ys), np.concatenate(subs)


def test_subject_swap_preserves_per_subject_labels():
    X, y, s = _data(separated=True)
    res = fc.compactness_vs_subject_swap(X, y, s, n_perm=50, seed=1)
    assert res["unit"] == "subject"
    assert res["n_subjects"] == 6
    assert np.isfinite(res["observed"]) and 0 < res["p_one_tailed"] <= 1


def test_subject_swap_detects_real_state_difference():
    X, y, s = _data(separated=True)
    p_real = fc.compactness_vs_subject_swap(X, y, s, n_perm=100, seed=1)["p_one_tailed"]
    Xn, yn, sn = _data(separated=False)
    p_null = fc.compactness_vs_subject_swap(Xn, yn, sn, n_perm=100, seed=1)["p_one_tailed"]
    assert p_real < p_null


def test_compactness_summary_reports_both_permutation_units():
    X, y, s = _data(separated=True)
    summ = fc.compactness_summary(X, y, s, n_perm=50, seed=1)
    assert {"fisher_p_vs_random", "fisher_p_subject_swap", "n_perm_subjects"} <= summ.keys()
    assert summ["n_perm_subjects"] == 6


def test_ablation_subsets_covers_every_available_feature():
    cols = fo.all_feature_columns(pd.DataFrame(columns=["subject_id", *fo.FEATURE_GROUPS["time"],
                                                        "abs_TOTAL", "LF_frac", "d_alert_abs"]))
    feat = pd.DataFrame(np.zeros((5, len(cols))), columns=cols)
    feat["subject_id"] = "01"
    base = fo.resolve_subsets(feat, {"time": ["time"], "all": ["time", "freq_abs", "freq_frac", "d_alert"]})
    subsets = fo.ablation_subsets(feat, base)
    for c in cols:
        assert subsets.get(c) == [c], f"{c} left un-ablated"
    assert subsets["all_minus_time"] == [c for c in cols if c not in fo.FEATURE_GROUPS["time"]]
    assert "all_minus_dynamics" not in subsets  # group absent from the table


def test_resolve_subsets_handles_raw_column_names():
    feat = pd.DataFrame({"sigma": [1.0], "abs_TOTAL": [2.0], "d_alert_abs": [3.0]})
    resolved = fo.resolve_subsets(feat, {"time": ["time"], "total_power": ["abs_TOTAL"]},
                                  frozenset({"total_power"}))
    assert resolved["time"] == ["sigma"]
    assert resolved["total_power"] == ["abs_TOTAL"]
