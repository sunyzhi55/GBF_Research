"""Subject-level (primary unit) additions to the LOSO main-table scripts.

Run:  pytest tests/test_loso_subject_level.py -v   (synthetic data, no real data needed)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))
sys.path.insert(0, str(_project_root / "scripts"))

import focus30_feature_ablation as fa  # noqa: E402
import focus30_cross_dataset as cd  # noqa: E402
import focus30_eval_metrics as em  # noqa: E402
import pandas as pd  # noqa: E402


def _separated_unequal(seed=0):
    """4 subjects, well-separated classes; subject 03 has far fewer windows."""
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for i in range(4):
        subj = f"{i:02d}"
        n_per = 10 if i == 3 else 60
        hi = rng.normal(0, 0.5, (n_per, 2)); lo = rng.normal(6.0, 0.5, (n_per, 2))
        X += [hi, lo]; y += [np.zeros(n_per, int), np.ones(n_per, int)]
        s += [[subj] * n_per, [subj] * n_per]
    return np.concatenate(X), np.concatenate(y), np.array(sum(s, []))


@pytest.mark.parametrize("mod", [fa, cd])
def test_loso_reports_subject_macro_median_and_auc(mod):
    X, y, s = _separated_unequal()
    res = mod.loso_linear_svm(X, y, s, seed=1)
    accs = [v["accuracy"] for v in res["per_subject"].values()]
    assert res["fold_acc_mean"] == pytest.approx(float(np.mean(accs)))
    assert res["fold_acc_median"] == pytest.approx(float(np.median(accs)))
    assert res["subject_macro_auc"] > 0.9
    assert res["pooled_auc"] > 0.9
    assert res["n_auc_subjects"] == 4
    for v in res["per_subject"].values():
        assert 0.0 <= v["auc"] <= 1.0


@pytest.mark.parametrize("mod", [fa, cd])
def test_loso_single_class_subject_excluded_from_auc(mod):
    X, y, s = _separated_unequal()
    # subject 03 keeps only class-0 windows -> accuracy counts, AUC does not
    keep = ~((s == "03") & (y == 1))
    res = mod.loso_linear_svm(X[keep], y[keep], s[keep], seed=1)
    assert res["n_folds"] == 4
    assert res["n_auc_subjects"] == 3
    assert np.isnan(res["per_subject"]["03"]["auc"])
    assert res["per_subject"]["03"]["accuracy"] >= 0.0


# ── eval_metrics pass-line checks (supervisor 20261120) ─────────────


def _ci_row(dataset, grid, subset, pooled, macro):
    return {"dataset": dataset, "grid": grid, "subset": subset,
            "accuracy": pooled, "subj_macro_acc": macro}


def test_pass_lines_both_pass():
    ci = pd.DataFrame([_ci_row("FatigueGuard", "256/128", "time", 0.837, 0.80),
                       _ci_row("GAIPAT", "256/128", "time", 0.947, 0.93)])
    pl = em.pass_line_checks(ci)
    assert pl["fg_time"]["pass"] is True          # drop 3.7pp <= 5pp
    assert pl["fg_time"]["drop_pp"] == pytest.approx(3.7, abs=0.01)
    assert pl["gaipat_time"]["pass"] is True      # 93% >= 85%
    assert pl["gaipat_time"]["grid"] == "256/128"


def test_pass_lines_fg_drop_too_large_and_gaipat_below_threshold():
    ci = pd.DataFrame([_ci_row("FatigueGuard", "256/128", "time", 0.837, 0.78),
                       _ci_row("GAIPAT", "256/128", "time", 0.947, 0.84)])
    pl = em.pass_line_checks(ci)
    assert pl["fg_time"]["pass"] is False         # drop 5.7pp > 5pp
    assert pl["gaipat_time"]["pass"] is False     # 84% < 85%


def test_pass_lines_missing_dataset_reported_not_crash():
    ci = pd.DataFrame([_ci_row("FatigueGuard", "256/128", "time", 0.837, 0.82)])
    pl = em.pass_line_checks(ci)
    assert pl["fg_time"]["pass"] is True
    assert pl["gaipat_time"]["status"] == "missing"