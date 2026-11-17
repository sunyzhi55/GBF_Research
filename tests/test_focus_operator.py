"""Unit tests for the focus-fingerprint OPERATOR (focus_operator) and
compactness (focus_compactness) pure functions.

Run:  pytest tests/test_focus_operator.py -v   (no data / GPU / torch needed)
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

from analysis import focus_compactness as fc  # noqa: E402
from analysis import focus_operator as fo  # noqa: E402


# ── operator: periodogram / window frequency features ────────────────


def test_window_periodogram_peaks_at_tone():
    fs, n = 30.0, 256
    t = np.arange(n) / fs
    sig = np.sin(2 * np.pi * 1.0 * t) + 5.0  # 1 Hz tone (inside MF band)
    freqs, psd = fo.window_periodogram(sig, fs)
    assert freqs is not None
    peak = freqs[np.argmax(psd)]
    assert abs(peak - 1.0) < 0.2  # within one bin of 1 Hz


def test_window_periodogram_degenerate():
    f, p = fo.window_periodogram(np.ones(256), 30.0)
    assert f is None and p is None
    f2, p2 = fo.window_periodogram(np.array([1.0, 2.0]), 30.0)
    assert f2 is None


def test_window_freq_features_bands_and_fracs():
    fs, n = 30.0, 256
    rng = np.random.default_rng(0)
    sig = rng.normal(10, 2, n)
    feats, spec = fo.window_freq_features(sig, fs, fo.DEFAULT_BANDS, fo.DEFAULT_SPEC_BAND)
    assert feats["abs_TOTAL"] > 0
    # LF + MF ~ TOTAL (shared boundary half-weighted)
    assert feats["abs_LF"] + feats["abs_MF"] == pytest.approx(feats["abs_TOTAL"], rel=0.05)
    assert 0.0 <= feats["LF_frac"] <= 1.0
    # 0.5 Hz is not on the coarse 256-window bin grid (df~0.117), so one
    # inter-bin trapezoid belongs to TOTAL but to neither LF nor MF -> the
    # fractions sum to slightly under 1; allow a resolution-sized tolerance.
    assert feats["LF_frac"] + feats["MF_frac"] == pytest.approx(1.0, abs=0.05)
    assert spec is not None and spec.ndim == 1 and spec.size > 0


# ── operator: D_alert abs vs norm ────────────────────────────────────


def _two_state_specs(rng, n_high=60, n_low=60, dim=16):
    high = rng.normal(1.0, 0.1, size=(n_high, dim))
    # low focus: scaled-up (bigger magnitude, similar shape) -> abs separates, norm less so
    low = high.mean(axis=0) * 3.0 + rng.normal(0, 0.1, size=(n_low, dim))
    return high, low


def test_add_d_alert_abs_separates_states():
    rng = np.random.default_rng(1)
    high, low = _two_state_specs(rng)
    spec = np.concatenate([high, low], axis=0)
    feat = pd.DataFrame({"state": ["alert"] * len(high) + ["fatigue"] * len(low)})
    feat = fo.add_d_alert(feat, spec, k=4, seed=42)
    hi = feat.loc[feat.state == "alert", "d_alert_abs"].median()
    lo = feat.loc[feat.state == "fatigue", "d_alert_abs"].median()
    assert lo > hi  # low-focus windows farther from the high-focus library


def test_add_d_alert_handles_empty():
    feat = pd.DataFrame({"state": ["alert", "fatigue"]})
    out = fo.add_d_alert(feat, np.zeros((0, 0)), k=4)
    assert out["d_alert_abs"].isna().all() and out["d_alert_norm"].isna().all()


# ── operator: drift_window_features ──────────────────────────────────


def test_drift_window_features_schema():
    rng = np.random.default_rng(2)
    drift = rng.gamma(3.0, 10.0, size=600)
    rows, specs = fo.drift_window_features(drift, window_size=256, stride=128, fs=30.0,
                                           bands=fo.DEFAULT_BANDS, spec_band=fo.DEFAULT_SPEC_BAND,
                                           meta={"subject_id": "01", "task_type": "easy", "state": "alert"})
    assert len(rows) >= 2 and len(rows) == len(specs)
    r = rows[0]
    for key in ("subject_id", "state", "window_idx", "sigma", "iqr", "theta", "k",
                "abs_LF", "abs_TOTAL", "LF_frac"):
        assert key in r
    assert r["sigma"] > 0 and np.isfinite(r["abs_TOTAL"])


# ── operator v1.0: extract_operator (frozen, deterministic, label-free) ──


def test_extract_operator_shape_and_determinism():
    rng = np.random.default_rng(11)
    dev = rng.gamma(3.0, 10.0, size=1000)
    a = fo.extract_operator(dev, fs=30.0, window=256, stride=128)
    b = fo.extract_operator(dev, fs=30.0, window=256, stride=128)
    assert a.shape[1] == 3                                    # sigma, iqr, theta
    assert a.shape[0] == len(range(0, 1000 - 256 + 1, 128))   # one row per usable window
    assert np.array_equal(a, b)                               # deterministic (no RNG)
    ak = fo.extract_operator(dev, window=256, stride=128, with_k=True)
    assert ak.shape == (a.shape[0], 4)                        # + k auxiliary
    assert np.array_equal(ak[:, :3], a)


def test_extract_operator_is_label_free_and_matches_atomic_estimator():
    # only deviation (+ optional valid) goes in; there is no state/label argument
    rng = np.random.default_rng(12)
    dev = rng.gamma(2.5, 12.0, size=600)
    out = fo.extract_operator(dev, window=256, stride=128, with_k=True)
    s, i, t, k = fo.window_time_features(dev[0:256])
    assert out[0] == pytest.approx([s, i, t, k], rel=1e-9, abs=1e-9)


def test_extract_operator_valid_mask_drops_invalid_window():
    rng = np.random.default_rng(14)
    dev = rng.gamma(3.0, 10.0, size=1000)
    n_all = fo.extract_operator(dev, valid=None, window=256, stride=128).shape[0]
    valid = np.ones(1000, dtype=bool)
    valid[0:200] = False            # first window left with 56 valid frames (< 128) -> dropped
    n_masked = fo.extract_operator(dev, valid=valid, window=256, stride=128).shape[0]
    assert n_masked == n_all - 1


def test_extract_operator_low_focus_wider_than_high():
    rng = np.random.default_rng(13)
    high = rng.gamma(3.0, 8.0, size=1200)     # narrow spread
    low = rng.gamma(1.5, 40.0, size=1200)     # wide spread + heavy tail
    sig_high = fo.extract_operator(high, window=256, stride=128)[:, 0].mean()
    sig_low = fo.extract_operator(low, window=256, stride=128)[:, 0].mean()
    assert sig_low > sig_high


def test_operator_output_contract_constants():
    assert fo.OPERATOR_OUTPUT == ("sigma", "iqr", "theta", "k")
    assert fo.OPERATOR_CORE == ("sigma", "iqr")
    assert fo.OPERATOR_SUPPORT == ("theta",)
    assert fo.OPERATOR_AUX == ("k",)
    # excluded (freq / d_alert_norm) features must never leak into the frozen output
    assert not (set(fo.OPERATOR_EXCLUDED) & set(fo.OPERATOR_OUTPUT))
    feat = pd.DataFrame({"sigma": [1], "iqr": [1], "theta": [1], "k": [1],
                         "LF_frac": [1], "d_alert_norm": [1]})
    assert fo.operator_output_columns(feat) == ["sigma", "iqr", "theta", "k"]


# ── operator: subject inclusion + feature columns ────────────────────


def _sandbox_tmp_dir(name: str) -> Path:
    """Sandbox-safe tmp dir (pytest tmp_path may be unwritable here; mirrors
    the ``_make_tmp_dir`` pattern in ``test_txt_adapter.py``)."""
    d = Path(__file__).resolve().parent.parent / "outputs" / "_test_tmp" / "focus_operator" / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_load_subject_inclusion():
    p = _sandbox_tmp_dir("inclusion") / "included_subjects.csv"
    pd.DataFrame({"id": ["1", "2", "13"], "included_in_main": [True, True, False]}).to_csv(p, index=False)
    ids = fo.load_subject_inclusion(p)
    assert ids == ["01", "02"]  # zero-padded, 13 filtered out


def test_load_subject_inclusion_missing():
    assert fo.load_subject_inclusion("no_such_file.csv") is None


def test_feature_columns_and_groups():
    feat = pd.DataFrame({"sigma": [1], "iqr": [1], "theta": [1], "k": [1],
                         "abs_LF": [1], "LF_frac": [1], "d_alert_abs": [1], "d_alert_norm": [1]})
    assert fo.feature_columns(feat, ["time"]) == ["sigma", "iqr", "theta", "k"]
    assert "d_alert_abs" in fo.feature_columns(feat, ["d_alert"])
    groups = fo.available_groups(feat)
    assert "time" in groups and "d_alert" in groups
    assert "dynamics" not in groups  # absent columns -> group not available


def test_build_operator_features_end_to_end():
    # tiny synthetic gamma table + frame_deviations.npz
    tmp = _sandbox_tmp_dir("operator_e2e")
    rng = np.random.default_rng(3)
    rows = []
    store = {}
    for subj in ("01", "02"):
        for task in ("easy",):
            for state in ("alert", "fatigue"):
                drift = rng.gamma(3.0 if state == "alert" else 1.5, 8.0 if state == "alert" else 30.0, 700)
                store[f"{subj}_{task}_{state}"] = drift.astype(np.float32)
                for wi, start in enumerate(range(0, 700 - 256 + 1, 128)):
                    w = drift[start:start + 256]
                    rows.append({"subject_id": subj, "task_type": task, "state": state,
                                 "window_idx": wi, "window_start": start, "std_dev": w.std(ddof=1),
                                 "iqr": np.percentile(w, 75) - np.percentile(w, 25),
                                 "theta_hat": 10.0, "k_hat": 3.0})
    gpath = tmp / "gamma_params_table.csv"
    pd.DataFrame(rows).to_csv(gpath, index=False)
    npath = tmp / "frame_deviations.npz"
    np.savez(npath, **store)
    feat = fo.build_operator_features(gpath, npath, fo.default_config(), include_subjects=["01", "02"])
    assert not feat.empty
    assert {"sigma", "iqr", "theta", "abs_TOTAL", "d_alert_abs", "d_alert_norm"} <= set(feat.columns)
    # low focus should have larger sigma
    assert feat.loc[feat.state == "fatigue", "sigma"].median() > feat.loc[feat.state == "alert", "sigma"].median()
    # subject inclusion filter works
    feat1 = fo.build_operator_features(gpath, npath, fo.default_config(), include_subjects=["01"])
    assert set(feat1.subject_id) == {"01"}


# ── compactness ──────────────────────────────────────────────────────


def _separated(rng, n=80, d=4, gap=6.0):
    hi = rng.normal(0, 0.5, size=(n, d))
    lo = rng.normal(gap, 0.5, size=(n, d))
    X = np.concatenate([hi, lo], axis=0)
    y = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    s = np.array([f"{i%10:02d}" for i in range(2 * n)])
    return X, y, s


def test_compactness_separated_clusters():
    rng = np.random.default_rng(4)
    X, y, s = _separated(rng)
    assert fc.between_class_distance(X, y) > 5
    assert fc.within_class_scatter(X, y) < 1.5
    assert fc.fisher_ratio(X, y) > 10
    assert fc.silhouette_state(X, y) > 0.5


def test_loso_centroid_assignment_high_for_separated():
    rng = np.random.default_rng(5)
    X, y, s = _separated(rng)
    out = fc.loso_centroid_assignment(X, y, s)
    assert out["overall_accuracy"] > 0.9
    assert out["mean_margin"] > 0


def test_compactness_vs_random_significant():
    rng = np.random.default_rng(6)
    X, y, s = _separated(rng)
    out = fc.compactness_vs_random(X, y, n_perm=200, seed=6, statistic="fisher")
    assert out["p_one_tailed"] <= 1 / 201


def test_compactness_overlapping_not_significant():
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, size=(120, 4))
    y = rng.integers(0, 2, 120)
    out = fc.compactness_vs_random(X, y, n_perm=200, seed=7, statistic="fisher")
    assert out["p_one_tailed"] > 0.05


def test_compactness_summary_end_to_end():
    rng = np.random.default_rng(8)
    X, y, s = _separated(rng)
    summ = fc.compactness_summary(X, y, s, n_perm=100, seed=8)
    assert summ["fisher_ratio"] > 5
    assert summ["loso_centroid_accuracy"] > 0.9
    assert summ["fisher_p_vs_random"] <= 1 / 101
    assert "loso_per_subject_accuracy" in summ
