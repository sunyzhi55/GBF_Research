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
