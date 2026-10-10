"""Unit tests for the GBF joint-separability pure module (analysis.focus_separability)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from analysis import focus_separability as fs  # noqa: E402


def test_well_separated_states_high_sr_low_overlap():
    rng = np.random.default_rng(0)
    hi = rng.normal(loc=[0.0, 0.0], scale=0.4, size=(300, 2))
    lo = rng.normal(loc=[6.0, 6.0], scale=0.4, size=(300, 2))
    s = fs.separation_summary(hi, lo, n_perm=200, seed=1)
    assert s["SR"] > 2.0                       # far apart relative to spread
    assert s["ellipse_overlap_frac_of_min"] < 0.05
    assert s["SR_perm_p"] < 0.05
    assert s["ell_high"] is not None and s["ell_low"] is not None


def test_overlapping_states_low_sr_high_overlap():
    rng = np.random.default_rng(1)
    hi = rng.normal(loc=[0.0, 0.0], scale=1.0, size=(300, 2))
    lo = rng.normal(loc=[0.1, 0.1], scale=1.0, size=(300, 2))
    s = fs.separation_summary(hi, lo, n_perm=200, seed=2)
    assert s["SR"] < 0.5                       # barely separated
    assert s["ellipse_overlap_frac_of_min"] > 0.5
    assert s["SR_perm_p"] > 0.05               # not distinguishable from random labels


def test_gbf_separates_more_than_negative_control():
    rng = np.random.default_rng(2)
    # GBF-like: states differ; control-like: states identical
    gbf_hi = rng.normal([0, 0], 0.5, (200, 2)); gbf_lo = rng.normal([3, 3], 0.8, (200, 2))
    ctl_hi = rng.normal([0, 0], 1.0, (200, 2)); ctl_lo = rng.normal([0, 0], 1.0, (200, 2))
    s_gbf = fs.separation_summary(gbf_hi, gbf_lo, n_perm=200, seed=3)
    s_ctl = fs.separation_summary(ctl_hi, ctl_lo, n_perm=200, seed=3)
    assert s_gbf["SR"] > s_ctl["SR"]
    assert s_gbf["ellipse_overlap_frac_of_min"] < s_ctl["ellipse_overlap_frac_of_min"]


def test_degenerate_too_few_points():
    hi = np.zeros((2, 2)); lo = np.zeros((2, 2))
    s = fs.separation_summary(hi, lo)
    assert np.isnan(s["SR"]) and s["ell_high"] is None
