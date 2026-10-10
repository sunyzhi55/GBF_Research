"""Unit tests for the GBF MMD pure module (analysis.focus_mmd)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis import focus_mmd as fm  # noqa: E402


def _two_state_data(n_subj=6, per=40, sep=5.0, within=0.5, jitter=0.2, seed=0):
    """Synthetic: subjects tight within a state, states far apart."""
    rng = np.random.default_rng(seed)
    Xs, ys, ss = [], [], []
    for si in range(n_subj):
        j = rng.normal(0.0, jitter, 2)
        for c, center in ((0, [0.0, 0.0]), (1, [sep, sep])):
            pts = rng.normal(0.0, within, (per, 2)) + np.array(center) + j
            Xs.append(pts)
            ys.append(np.full(per, c))
            ss.append(np.full(per, str(si)))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ss)


def test_median_bandwidth_positive_and_deterministic():
    X = np.random.default_rng(1).normal(size=(200, 3))
    b1 = fm.median_bandwidth(X)
    b2 = fm.median_bandwidth(X)
    assert b1 > 0 and b1 == b2


def test_median_bandwidth_degenerate_fallback():
    X = np.zeros((50, 2))  # all identical -> median distance 0 -> fallback 1.0
    assert fm.median_bandwidth(X) == 1.0


def test_mmd_identical_sets_is_zero():
    P = np.random.default_rng(2).normal(size=(30, 2))
    assert fm.mmd_rbf(P, P, sigma=1.0) == 0.0


def test_mmd_shifted_sets_positive_and_symmetric():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(40, 2))
    Q = rng.normal(size=(40, 2)) + 4.0
    sigma = fm.median_bandwidth(np.vstack([P, Q]))
    m_pq = fm.mmd_rbf(P, Q, sigma)
    m_qp = fm.mmd_rbf(Q, P, sigma)
    assert m_pq > 0.0
    assert abs(m_pq - m_qp) < 1e-6  # symmetric (Gram-trick float tolerance)


def test_mmd_empty_returns_zero():
    P = np.random.default_rng(4).normal(size=(10, 2))
    assert fm.mmd_rbf(P, np.zeros((0, 2)), sigma=1.0) == 0.0


def test_per_subject_mmd_structure_and_separability():
    X, y, s = _two_state_data()
    rows = fm.per_subject_mmd(X, y, s)
    # 6 subjects x 2 states, each with >=2 windows
    assert len(rows) == 12
    for r in rows:
        assert set(r) >= {"subject_id", "state", "n_windows", "intra_mmd",
                          "inter_mmd", "separability"}
        assert r["intra_mmd"] >= 0.0 and r["inter_mmd"] >= 0.0
        # well-separated states, tight subjects -> inter > intra
        assert r["separability"] > 1.0


def test_per_subject_mmd_single_state_returns_empty():
    X = np.random.default_rng(5).normal(size=(50, 2))
    y = np.zeros(50, dtype=int)  # only one state
    s = np.array([str(i % 5) for i in range(50)])
    assert fm.per_subject_mmd(X, y, s) == []


def test_summarize_mmd_reports_both_states_and_direction():
    X, y, s = _two_state_data()
    rows = fm.per_subject_mmd(X, y, s)
    summ = fm.summarize_mmd(rows)
    assert set(summ.keys()) == {0, 1}
    for c in (0, 1):
        rec = summ[c]
        assert rec["n_subjects"] == 6
        assert rec["inter_gt_intra_frac"] == 1.0  # every subject separable
        assert rec["inter_mean"] > rec["intra_mean"]
        assert "wilcoxon_p" in rec and "ttest_p" in rec
        assert rec["wilcoxon_p"] < 0.05


def test_summarize_mmd_empty():
    assert fm.summarize_mmd([]) == {}
