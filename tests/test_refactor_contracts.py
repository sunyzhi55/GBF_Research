"""Contract tests for the de-duplication done in the refactor (P2b).

These lock the *equivalence* claims that ``tools/expected_changes.txt`` declares,
so a future edit to a shared helper cannot silently drift away from the behaviour
the frozen artefacts were produced with:

* ``normalize.zscore`` == the five inlined z-score copies it replaced;
* ``subjects.load_included`` reproduces each caller's historical policy
  (``condition == "all"`` filter, ``true``/``1``/``yes`` literals, strict mode);
* ``plotting.draw_ellipse`` is a no-op for a missing ellipse (the separability
  panels rely on that when a mode has too few subjects);
* ``focus_eval.loso_fold_stats`` returns exactly the column sets the two tables
  need (``state_split`` on for FatigueGuard, off for GAIPAT).

Only numpy/pandas are required; the sklearn-dependent test skips itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis import normalize  # noqa: E402
from analysis import subjects  # noqa: E402


# ── z-score: the five replaced copies were literally this ───────────────────


def _old_copy(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def test_zscore_matches_the_inlined_copies():
    rng = np.random.default_rng(0)
    X = rng.normal(10.0, 3.0, size=(40, 4))
    assert np.array_equal(normalize.zscore(X), _old_copy(X))


def test_zscore_reference_matches_training_fold_normalisation():
    rng = np.random.default_rng(1)
    X = rng.normal(0.0, 2.0, size=(30, 3))
    tr, te = X[:20], X[20:]
    mu, sd = tr.mean(0), tr.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    assert np.array_equal(normalize.zscore(te, ref=tr), (te - mu) / sd)


def test_zscore_keeps_constant_columns_finite():
    X = np.column_stack([np.ones(10), np.arange(10.0)])
    out = normalize.zscore(X)
    assert np.all(np.isfinite(out))
    assert np.allclose(out[:, 0], 0.0)


# ── subject inclusion: one parser, three historical policies ────────────────


def _gate_csv(tmp_path: Path, with_condition: bool = True) -> Path:
    rows = [
        {"id": "1", "condition": "all", "included_in_main": True},
        {"id": "2", "condition": "all", "included_in_main": True},
        {"id": "13", "condition": "all", "included_in_main": False},
        {"id": "1", "condition": "easy", "included_in_main": True},
    ]
    df = pd.DataFrame(rows)
    if not with_condition:
        df = df.drop(columns=["condition"])
    path = tmp_path / "included_subjects.csv"
    df.to_csv(path, index=False)
    return path


def test_load_included_all_condition_policy(tmp_path):
    path = _gate_csv(tmp_path)
    # channel_comparison / tf_asymmetry: only the primary "all" condition
    assert subjects.load_included(path, condition="all") == {"01", "02"}
    # focus_operator public helper: no condition filter, sorted list, zero-padded
    assert subjects.load_included_list(path) == ["01", "02"]


def test_load_included_accepts_legacy_true_literals(tmp_path):
    path = tmp_path / "gate.csv"
    pd.DataFrame({"id": ["3", "4"], "included_in_main": ["1", "yes"]}).to_csv(path, index=False)
    assert subjects.load_included(path) == {"03", "04"}
    # the narrow legacy callers only accepted the literal "true"
    assert subjects.load_included(path, accepted=("true",)) == set()


def test_load_included_missing_file_modes(tmp_path):
    missing = tmp_path / "nope.csv"
    assert subjects.load_included(missing) is None
    assert subjects.load_included(None) is None
    with pytest.raises(FileNotFoundError):
        subjects.load_included(missing, strict=True)


# ── ellipse: missing input must be a silent no-op ───────────────────────────


def test_draw_ellipse_ignores_missing_ellipse():
    from analysis.plotting import draw_ellipse

    class _Ax:
        def add_patch(self, *_a, **_k):
            raise AssertionError("should not draw")

        def plot(self, *_a, **_k):
            raise AssertionError("should not draw")

    draw_ellipse(_Ax(), None, "k")
    draw_ellipse(_Ax(), {}, "k")


# ── LOSO fold stats: both tables get exactly their old column sets ──────────


def test_loso_fold_stats_column_sets():
    pytest.importorskip("sklearn")
    from analysis import focus_eval as fe

    rng = np.random.default_rng(2)
    n_subj, per_subj = 6, 40
    X, y, s = [], [], []
    for i in range(n_subj):
        X.append(rng.normal(0, 1, size=(per_subj, 3)) + (2.0 if i % 2 else 0.0))
        y += [i % 2] * per_subj
        s += [f"{i:02d}"] * per_subj
    X, y, s = np.vstack(X), np.asarray(y), np.asarray(s)

    plain = fe.loso_fold_stats(X, y, s, seed=7, state_split=False)
    split = fe.loso_fold_stats(X, y, s, seed=7, state_split=True)

    assert set(plain["per_subject"]["00"]) == {"accuracy", "n_windows", "auc"}
    assert set(split["per_subject"]["00"]) == {"accuracy", "n_windows", "acc_high",
                                               "acc_low", "auc"}
    for key in ("accuracy", "n_windows", "n_folds", "fold_acc_mean", "fold_acc_median",
                "fold_acc_std", "subject_macro_auc", "n_auc_subjects", "pooled_auc"):
        assert key in plain and key in split
    assert plain["n_windows"] == split["n_windows"]
    # state_split must not change the pooled accuracy
    assert plain["accuracy"] == split["accuracy"]
