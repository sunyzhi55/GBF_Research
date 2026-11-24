"""Unit tests for evaluation-rigor primitives (focus_eval).

Run:  pytest tests/test_focus_eval.py -v   (no data / GPU needed)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis import focus_eval as fe  # noqa: E402


# ── confusion_metrics ────────────────────────────────────────────────


def test_confusion_metrics_counts_and_rates():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    cm = fe.confusion_metrics(y_true, y_pred)
    c = cm["confusion_counts"]
    assert (c["true_high_pred_high"], c["true_high_pred_low"],
            c["true_low_pred_high"], c["true_low_pred_low"]) == (2, 1, 1, 2)
    assert cm["accuracy"] == pytest.approx(4 / 6)
    assert cm["recall_high"] == pytest.approx(2 / 3)
    assert cm["recall_low"] == pytest.approx(2 / 3)
    assert cm["balanced_accuracy"] == pytest.approx(2 / 3)
    # row-normalised rows sum to 1
    for row in cm["confusion_row_norm"].values():
        assert sum(row) == pytest.approx(1.0)


def test_confusion_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    cm = fe.confusion_metrics(y, y)
    assert cm["accuracy"] == 1.0 and cm["balanced_accuracy"] == 1.0
    assert cm["confusion_counts"]["true_high_pred_low"] == 0
    assert cm["confusion_counts"]["true_low_pred_high"] == 0


# ── cluster_bootstrap_ci ─────────────────────────────────────────────


def _separated(n_subj=8, n_per=60, gap=6.0, seed=0):
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for i in range(n_subj):
        subj = f"{i:02d}"
        hi = rng.normal(0, 0.5, (n_per, 2)); lo = rng.normal(gap, 0.5, (n_per, 2))
        X += [hi, lo]; y += [np.zeros(n_per, int), np.ones(n_per, int)]
        s += [[subj] * n_per, [subj] * n_per]
    return np.concatenate(X), np.concatenate(y), np.array(sum(s, []))


def test_cluster_bootstrap_ci_separated_excludes_chance():
    X, y, s = _separated()
    yt, yp, ys = fe.loso_predictions(X, y, s, seed=1)
    ci = fe.cluster_bootstrap_ci(yt, yp, ys, n_boot=400, seed=1)
    assert ci["ci_low"] > 0.8            # well above chance
    assert ci["ci_low"] <= ci["ci_high"]
    assert ci["unit"] == "subject (cluster bootstrap)"


def test_cluster_bootstrap_ci_chance_contains_half():
    rng = np.random.default_rng(2)
    n = 400
    y = rng.integers(0, 2, n)
    yp = rng.integers(0, 2, n)
    s = np.array([f"{i % 8:02d}" for i in range(n)])
    ci = fe.cluster_bootstrap_ci(y, yp, s, n_boot=400, seed=2)
    assert ci["ci_low"] < 0.5 < ci["ci_high"]


# ── loso_predictions ─────────────────────────────────────────────────


def test_loso_predictions_separated_high_accuracy():
    X, y, s = _separated()
    yt, yp, ys = fe.loso_predictions(X, y, s, seed=3)
    assert yt.size == yp.size == ys.size == X.shape[0]
    assert (yt == y).all()
    assert (yp == yt).mean() > 0.9


# ── rebuild_time_features ────────────────────────────────────────────


def test_rebuild_time_features_schema_and_direction():
    rng = np.random.default_rng(4)
    store = {
        "01_easy_alert": rng.gamma(3.0, 8.0, 600),
        "01_easy_fatigue": rng.gamma(1.5, 40.0, 600),
    }
    feat = fe.rebuild_time_features(store, window=128, stride=64)
    assert {"subject_id", "task_type", "state", "sigma", "iqr", "theta", "k"} <= set(feat.columns)
    assert set(feat.state) == {"alert", "fatigue"}
    hi = feat.loc[feat.state == "alert", "sigma"].median()
    lo = feat.loc[feat.state == "fatigue", "sigma"].median()
    assert lo > hi
    # smaller stride -> more windows
    n_dense = len(fe.rebuild_time_features(store, window=128, stride=32))
    assert n_dense > len(feat)


# ── eval_subset end-to-end ───────────────────────────────────────────


def test_eval_subset_end_to_end():
    rng = np.random.default_rng(5)
    rows = []
    for i in range(4):
        subj = f"{i:02d}"
        for state, mu in (("alert", 10.0), ("fatigue", 40.0)):
            for w in range(50):
                rows.append({"subject_id": subj, "task_type": "easy", "state": state,
                             "sigma": rng.normal(mu, 1.0), "iqr": rng.normal(mu, 1.0),
                             "theta": rng.normal(mu, 1.0), "k": rng.normal(3, 0.5)})
    feat = pd.DataFrame(rows)
    out = fe.eval_subset(feat, ["sigma"], "all", n_boot=200, seed=5)
    assert out and out["accuracy"] > 0.9
    assert "ci_low" in out and "confusion_counts" in out and out["n_subjects"] == 4


# ── subject-level (macro) statistics: primary unit ──────────────────


def _unequal_windows():
    """Subject A: 100 windows all correct; subject B: 10 windows all wrong.

    Pooled accuracy = 100/110 ~ 0.909 but the macro (per-subject) mean is 0.5:
    the case where window-count weighting misleads the reviewer.
    """
    yt = np.array([0] * 50 + [1] * 50 + [0] * 5 + [1] * 5)
    yp = np.array([0] * 50 + [1] * 50 + [1] * 5 + [0] * 5)
    ys = np.array(["A"] * 100 + ["B"] * 10)
    return yt, yp, ys


def test_subject_level_metrics_macro_differs_from_pooled():
    yt, yp, ys = _unequal_windows()
    m = fe.subject_level_metrics(yt, yp, ys)
    assert m["subject_macro_accuracy"] == pytest.approx(0.5)
    assert m["subject_median_accuracy"] == pytest.approx(0.5)
    assert m["n_subjects"] == 2
    assert (yt == yp).mean() == pytest.approx(100 / 110)  # pooled stays available, differs
    assert m["per_subject"]["A"]["accuracy"] == 1.0
    assert m["per_subject"]["B"]["accuracy"] == 0.0


def test_subject_level_metrics_auc_per_subject_and_pooled():
    yt, yp, ys = _unequal_windows()
    # scores perfectly rank true classes within each subject (y=1 -> higher score)
    scores = yt.astype(float) + np.linspace(0, 0.1, yt.size)
    m = fe.subject_level_metrics(yt, yp, ys, scores=scores)
    assert m["subject_macro_auc"] == pytest.approx(1.0)
    assert m["pooled_auc"] == pytest.approx(1.0)
    assert m["n_auc_subjects"] == 2


def test_subject_level_metrics_single_class_subject_excluded_from_auc():
    yt = np.array([0, 0, 1, 1, 0, 0])
    yp = np.array([0, 0, 1, 1, 0, 1])
    ys = np.array(["A", "A", "A", "A", "B", "B"])  # B has only class 0
    scores = yt.astype(float)
    m = fe.subject_level_metrics(yt, yp, ys, scores=scores)
    assert m["n_subjects"] == 2
    assert m["n_auc_subjects"] == 1
    assert m["subject_macro_auc"] == pytest.approx(1.0)  # A only
    assert np.isnan(m["per_subject"]["B"]["auc"])
    assert m["subject_macro_accuracy"] == pytest.approx((1.0 + 0.5) / 2)


def test_subject_level_metrics_no_scores_gives_nan_auc():
    yt, yp, ys = _unequal_windows()
    m = fe.subject_level_metrics(yt, yp, ys)
    assert np.isnan(m["subject_macro_auc"]) and np.isnan(m["pooled_auc"])
    assert m["n_auc_subjects"] == 0


def test_loso_predictions_with_scores():
    X, y, s = _separated()
    yt, yp, ys, scores = fe.loso_predictions(X, y, s, seed=1, with_scores=True)
    assert scores.shape == yt.shape
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(yt, scores) > 0.9
    # default call keeps the 3-tuple contract
    assert len(fe.loso_predictions(X, y, s, seed=1)) == 3


def test_macro_bootstrap_ci_resamples_subjects_not_windows():
    # 7 perfect subjects + 1 chance subject: macro mean 0.875; the CI must
    # reflect subject-level uncertainty (can drop well below the pooled value)
    accs = np.array([1.0] * 7 + [0.0])
    ci = fe.macro_bootstrap_ci(accs, n_boot=1000, seed=3)
    assert ci["ci_low"] < 0.75 < ci["ci_high"] <= 1.0
    assert ci["boot_mean"] == pytest.approx(0.875, abs=0.03)
    assert ci["unit"] == "subject (macro bootstrap)"


def test_macro_bootstrap_ci_degenerate_all_perfect():
    ci = fe.macro_bootstrap_ci(np.ones(5), n_boot=200, seed=0)
    assert ci["ci_low"] == ci["ci_high"] == 1.0


def test_eval_subset_reports_subject_level_primary():
    rng = np.random.default_rng(6)
    rows = []
    for i in range(4):
        subj = f"{i:02d}"
        for state, mu in (("alert", 10.0), ("fatigue", 40.0)):
            for w in range(50):
                rows.append({"subject_id": subj, "task_type": "easy", "state": state,
                             "sigma": rng.normal(mu, 1.0), "iqr": rng.normal(mu, 1.0),
                             "theta": rng.normal(mu, 1.0), "k": rng.normal(3, 0.5)})
    feat = pd.DataFrame(rows)
    out = fe.eval_subset(feat, ["sigma"], "all", n_boot=200, seed=6)
    assert out["subject_macro_accuracy"] > 0.9
    assert 0.0 <= out["subject_median_accuracy"] <= 1.0
    assert out["subject_macro_auc"] > 0.9
    assert out["macro_ci_low"] <= out["subject_macro_accuracy"] <= out["macro_ci_high"]
    assert out["n_auc_subjects"] == 4


def test_rebuild_time_features_nonoverlap_grid():
    rng = np.random.default_rng(7)
    store = {"01_easy_alert": rng.gamma(3.0, 8.0, 600)}
    n_overlap = len(fe.rebuild_time_features(store, window=128, stride=64))
    n_nonoverlap = len(fe.rebuild_time_features(store, window=128, stride=128))
    # non-overlapping: floor((600-128)/128)+1 = 4 windows; half-stride gives 8
    assert n_nonoverlap == 4
    assert n_overlap == 8
