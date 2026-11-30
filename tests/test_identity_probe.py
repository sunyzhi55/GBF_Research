"""Synthetic-data tests for the identity probe (src/analysis/experiments/identity_probe.py).

CPU-only, no real data needed. Key property under test: after purging, training
and test frame ranges are strictly disjoint (overlapping-window leakage guard).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis.experiments import identity_probe as ip  # noqa: E402

W = 256


def _grid(subjects=("01", "02", "03", "04", "05"), states=("alert", "sleepy"),
          tasks=("easy",), n=40, separable=False, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k, s in enumerate(subjects):
        center = np.full(4, k * 10.0) if separable else np.zeros(4)
        for st in states:
            for t in tasks:
                for i in range(n):
                    rows.append({"subject_id": s, "task_type": t, "state": st,
                                 "window_idx": i, "window_start": 128 * i,
                                 **{f: center[j] + rng.normal(0, 0.3)
                                    for j, f in enumerate(ip.FEATURES)}})
    return pd.DataFrame(rows)


def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _overlap(int1, int2):
    for a, b in int1:
        for c, d in int2:
            if a < d and c < b:
                return True
    return False


def test_purged_folds_have_disjoint_frames():
    d = _grid(n=40)
    a = ip.assign_folds(d, n_folds=5, seed=42, window=W)
    keep = a[~a["purged"]]
    assert len(keep) > 0
    # frame-disjointness is required WITHIN each sequence (subject, task, state);
    # different states/tasks are separate recordings, not shared frames.
    for _, seq in keep.groupby(["subject_id", "task_type", "state"]):
        for f in seq["fold"].unique():
            te = seq[seq["fold"] == f]
            tr = seq[seq["fold"] != f]
            te_iv = _merge([(int(s), int(s) + W) for s in te["window_start"]])
            tr_iv = _merge([(int(s), int(s) + W) for s in tr["window_start"]])
            assert not _overlap(te_iv, tr_iv), f"fold {f}: train/test frames overlap"


def test_stratified_block_balance():
    d = _grid(n=40)
    a = ip.assign_folds(d, n_folds=5, seed=42, window=W)
    anchors = a[a["window_start"] % W == 0]
    for _, g in anchors.groupby(["subject_id", "task_type", "state"]):
        counts = g.groupby("fold")["block_id"].nunique()
        assert counts.max() - counts.min() <= 1


def test_separable_identity_high_acc():
    d = _grid(separable=True, n=40)
    res = ip.run_probe(d, n_folds=5, n_reps=2, seed=42, window=W)
    assert res["macro_id_acc"] > 0.9


def test_noise_identity_near_chance():
    d = _grid(separable=False, n=40)
    res = ip.run_probe(d, n_folds=5, n_reps=2, seed=42, window=W)
    assert res["macro_id_acc"] < 0.45  # chance = 1/5 = 0.2


def test_missing_windows_and_odd_tail():
    d = _grid(n=37)
    d = d.drop(d.sample(frac=0.2, random_state=1).index).reset_index(drop=True)
    a = ip.assign_folds(d, n_folds=5, seed=7, window=W)
    assert (a["fold"] >= 0).any()
    res = ip.run_probe(d, n_folds=5, n_reps=1, seed=7, window=W)
    assert np.isfinite(res["macro_id_acc"])


def test_same_seed_reproducible():
    d = _grid(n=20)
    a1 = ip.assign_folds(d, n_folds=5, seed=42, window=W)
    a2 = ip.assign_folds(d, n_folds=5, seed=42, window=W)
    pd.testing.assert_frame_equal(a1, a2)


def test_permutation_null_near_chance():
    d = _grid(separable=False, n=40)
    pn = ip.permutation_null(d, n_perm=20, n_folds=5, seed=42, window=W)
    assert 0.05 <= pn["null_mean"] <= 0.45


def test_permutation_null_breaks_separable_identity():
    # with strong identity structure the OBSERVED acc is high, but the null
    # (window-level label shuffle) must collapse to chance — a subject-level
    # bijection would NOT (ID-Acc is invariant under class renaming).
    d = _grid(separable=True, n=40)
    res = ip.run_probe(d, n_folds=5, n_reps=1, seed=42, window=W)
    pn = ip.permutation_null(d, n_perm=20, n_folds=5, seed=42, window=W)
    assert res["macro_id_acc"] > 0.9
    assert pn["null_mean"] < 0.45  # chance = 1/5 = 0.2