"""Unit tests for the core-experiment statistics and Gamma fitting.

Run:  pytest tests/test_core_experiment_stats.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis.delta_framework import delta_channel_analysis, delta_windows  # noqa: E402
from analysis.fft_features import (  # noqa: E402
    band_edges,
    fft_features,
    normalized_psd,
    paired_delta_summary,
)
from analysis.gamma_window import (  # noqa: E402
    build_aggregated_rows,
    fit_gamma_mle,
    sliding_window_starts,
)
from analysis.stats_tests import (  # noqa: E402
    cluster_metrics,
    cohen_dav,
    cohen_dz,
    confidence_ellipse_params,
    ellipse_overlap_fraction,
    evaluate_channel,
    hotelling_t2_paired,
    paired_h1_tests,
    permutation_test_sr,
    separation_metrics,
)


# ── Gamma fitting ────────────────────────────────────────────────────


@pytest.mark.parametrize("k,theta", [(2.5, 3.0), (0.8, 12.0), (5.0, 1.1)])
def test_fit_gamma_mle_recovers_params(k, theta):
    rng = np.random.default_rng(0)
    sample = rng.gamma(k, theta, size=4000)
    k_hat, theta_hat, ll, ks_s, ks_p, n_inv = fit_gamma_mle(sample)
    assert np.isfinite(k_hat) and np.isfinite(theta_hat)
    assert abs(k_hat - k) / k < 0.15
    assert abs(theta_hat - theta) / theta < 0.15
    assert ks_p > 0.01  # goodness of fit should not reject the true model
    assert n_inv == 0


def test_fit_gamma_mle_handles_degenerate_input():
    k, th, *_ , n_inv = fit_gamma_mle(np.zeros(256))
    assert not np.isfinite(k)
    k, th, *_ , n_inv = fit_gamma_mle(np.ones(256))
    assert not np.isfinite(k)
    k, *_ = fit_gamma_mle(np.concatenate([np.full(32, 1.0), np.full(224, 5.0)]))
    assert np.isfinite(k)  # constant-ish but variable windows still fit


def test_sliding_window_starts():
    assert sliding_window_starts(1000, 256, 128)[0] == 0
    assert len(sliding_window_starts(1000, 256, 128)) == 6
    assert sliding_window_starts(100, 256, 128) == []


# ── Effect sizes ─────────────────────────────────────────────────────


def test_cohen_dz_known_value():
    diff = np.array([1.0, 1.2, 0.8, 1.1, 0.9])
    # mean=1.0, sd(ddof=1)=0.158114
    assert abs(cohen_dz(diff) - 1.0 / diff.std(ddof=1)) < 1e-12


def test_cohen_dav_known_value():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 7.0])
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    assert abs(cohen_dav(y, x) - (y.mean() - x.mean()) / pooled) < 1e-12


# ── H1 paired tests ──────────────────────────────────────────────────


def test_paired_h1_detects_systematic_decrease():
    rng = np.random.default_rng(1)
    alert = rng.normal(3.0, 0.2, size=20)
    fatigue = alert - rng.normal(1.5, 0.3, size=20)  # all decrease
    res = paired_h1_tests(alert, fatigue, metric="k", expected_direction="decrease", n_boot=200, seed=1)
    assert res.diff_mean < 0
    assert res.n_consistent == 20
    assert res.consistency == 1.0
    assert res.p_wilcoxon < 0.001
    assert res.dz_aligned > 1.5  # positive = in the expected direction
    assert res.dz < 0  # raw sign: fatigue - alert < 0


def test_paired_h1_null_case_is_not_significant():
    rng = np.random.default_rng(2)
    alert = rng.normal(0, 1, size=20)
    fatigue = alert + rng.normal(0, 1, size=20)  # pure noise
    res = paired_h1_tests(alert, fatigue, metric="x", expected_direction="decrease", n_boot=200, seed=2)
    assert res.p_wilcoxon > 0.05


def test_hotelling_t2_paired():
    rng = np.random.default_rng(3)
    base = rng.normal(0, 0.1, size=(20, 2))
    diff = base + np.array([1.0, -0.5])  # strong systematic shift
    out = hotelling_t2_paired(diff)
    assert out["p"] < 0.001
    out0 = hotelling_t2_paired(rng.normal(0, 1, size=(20, 2)))
    assert out0["p"] > 0.05


# ── H2 compactness / separation ──────────────────────────────────────


def test_cluster_metrics_perfect_cluster():
    pts = np.array([[1.0, 1.0], [1.02, 0.98], [0.98, 1.01], [1.01, 1.02]])
    m = cluster_metrics(pts)
    assert m.mean_radius < 0.05
    assert m.cv_per_dim[0] < 0.05
    assert m.cv_per_dim[1] < 0.05


def test_separation_metrics_sr():
    a = np.array([[1.0, 1.0], [1.1, 0.9], [0.9, 1.1], [1.05, 1.0]])
    f = np.array([[5.0, 5.0], [5.1, 4.9], [4.9, 5.1], [5.05, 5.0]])
    sep = separation_metrics(a, f)
    # clusters ~0.1 radius, centroid distance ~5.66 -> SR >> 3
    assert sep["SR"] > 3


def test_separation_metrics_sr_near_one_when_overlapping():
    rng = np.random.default_rng(4)
    pooled = rng.normal(0, 5.0, size=(40, 2))  # one diffuse cloud
    a, f = pooled[:20], pooled[20:]
    sep = separation_metrics(a, f)
    assert sep["SR"] < 1.5


def test_permutation_test_sr_separated_vs_null():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 0.1, size=(20, 2))
    f = rng.normal(10, 0.1, size=(20, 2))
    out = permutation_test_sr(a, f, n_perm=300, seed=5)
    assert out["p_perm"] <= 1 / 301 * 1  # minimal achievable p with 300 perms
    assert out["p_perm"] < 0.01


def test_confidence_ellipse_and_overlap():
    rng = np.random.default_rng(6)
    a = rng.normal([0, 0], 0.1, size=(50, 2))
    f = rng.normal([10, 10], 0.1, size=(50, 2))
    ea = confidence_ellipse_params(a)
    ef = confidence_ellipse_params(f)
    ov = ellipse_overlap_fraction(ea, ef)
    assert not ov["overlapping"]
    # identical distributions -> strong overlap
    b = rng.normal([0, 0], 0.1, size=(50, 2))
    eb = confidence_ellipse_params(b)
    ov2 = ellipse_overlap_fraction(ea, eb)
    assert ov2["overlapping"]
    assert ov2["overlap_frac_of_min_ellipse"] > 0.5


def test_evaluate_channel_end_to_end():
    rng = np.random.default_rng(8)
    a = rng.normal([3.0, 1.0], 0.08, size=(20, 2))
    f = rng.normal([1.4, 4.2], 0.15, size=(20, 2))
    res = evaluate_channel(a, f, n_perm=200, seed=8)
    assert res["SR"] > 3
    assert not res["ellipse_overlapping"]
    assert res["alert_cv_dim1"] < 0.05
    assert res["SR_perm_p"] <= 1 / 201


# ── Aggregated fitting (supervisor revision 20260830) ────────────────


def test_build_aggregated_rows_pools_each_frame_once():
    rng = np.random.default_rng(9)
    d_easy_a = rng.gamma(3.0, 5.0, size=1200)
    d_hard_a = rng.gamma(3.0, 5.0, size=900)
    d_easy_f = rng.gamma(1.4, 40.0, size=1100)
    d_hard_f = rng.gamma(1.4, 40.0, size=1000)
    records = [
        ("01", "easy", "alert", d_easy_a),
        ("01", "hard", "alert", d_hard_a),
        ("01", "easy", "fatigue", d_easy_f),
        ("01", "hard", "fatigue", d_hard_f),
    ]
    rows = build_aggregated_rows(records)
    by = {(r["task_mode"], r["state"]): r for r in rows}
    # primary pooled rows count every frame exactly once (no window overlap)
    assert by[("all", "alert")]["sample_count"] == 2100
    assert by[("all", "fatigue")]["sample_count"] == 2100
    assert by[("easy", "alert")]["sample_count"] == 1200
    assert by[("hard", "fatigue")]["sample_count"] == 1000
    assert by[("all", "alert")]["n_sequences"] == 2
    # parameters recover the ground truth
    assert abs(by[("all", "alert")]["k_hat"] - 3.0) < 0.4
    assert abs(by[("all", "fatigue")]["k_hat"] - 1.4) < 0.3
    assert by[("all", "fatigue")]["theta_hat"] > by[("all", "alert")]["theta_hat"]


# ── Δ framework (plan v3, supervisor 20260831) ────────────────────────


def _make_delta_df(n_subjects: int = 10, n_alert: int = 30, n_fatigue: int = 30, seed: int = 0):
    """Synthetic window table: θ rises in fatigue for most subjects."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_subjects):
        subj = f"{i + 1:02d}"
        base_theta = 60.0 + rng.normal(0, 15)
        for wi in range(n_alert):
            rows.append({"subject_id": subj, "task_type": "hard", "state": "alert",
                         "window_idx": wi, "theta_hat": base_theta + rng.normal(0, 5),
                         "k_hat": 3.0, "std_dev": 25.0, "iqr": 30.0})
        shift = rng.normal(45, 8) if i < n_subjects - 1 else -10  # one counter-direction subject
        for wi in range(n_fatigue):
            rows.append({"subject_id": subj, "task_type": "hard", "state": "fatigue",
                         "window_idx": wi, "theta_hat": base_theta + shift + rng.normal(0, 8),
                         "k_hat": 3.0, "std_dev": 35.0, "iqr": 45.0})
    return pd.DataFrame(rows)


def test_delta_framework_detects_consistent_theta_rise():
    df = _make_delta_df()
    results, summary = delta_channel_analysis(
        df, "hard", "adf", ("theta",),
        expected_directions={"theta": "increase"}, n_boot=200, n_boot_subject=300, seed=1,
    )
    theta = next(r for r in results if r.metric == "theta")
    assert theta.p_wilcoxon_two_sided < 0.01
    assert theta.dz_aligned > 1.5
    assert theta.n_consistent == theta.n_subjects - 1  # one counter-direction subject
    assert not summary.empty and "delta_median_theta" in summary.columns
    assert (summary["ci_low_theta"] > 0).sum() == theta.n_subjects - 1


def test_delta_windows_shapes_and_labels():
    df = _make_delta_df(n_subjects=5, n_alert=10, n_fatigue=10)
    pack = delta_windows(df, "hard", ("theta", "k"), "task_type")
    assert pack is not None
    X, y, subjects, metrics = pack
    assert X.shape == (100, 2)
    assert set(np.unique(y)) == {0, 1}
    assert metrics == ("theta", "k")
    # alert windows: within-alert deltas centered near zero
    assert abs(X[y == 0, 0].mean()) < 5.0
    # fatigue windows: positive deltas (theta rise)
    assert X[y == 1, 0].mean() > 30


def test_delta_framework_pca_is_random_for_null_channel():
    df = _make_delta_df(seed=3)
    df["pc1"] = rng = np.random.default_rng(5).normal(0, 1, len(df))  # pure noise
    results, _ = delta_channel_analysis(
        df, "hard", "facial", ("pc1",),
        expected_directions={"pc1": "none"}, n_boot=200, n_boot_subject=300, seed=3,
    )
    pc1 = next(r for r in results if r.metric == "pc1")
    assert pc1.consistency < 0.6  # negative control: direction ≈ random
    assert pc1.p_wilcoxon_two_sided > 0.05


# ── FFT frequency-domain functions (plan v3, exp. 6) ──────────────────


def test_fft_features_magnitude_of_sine():
    """A pure sine with 9 cycles per window should peak at rfft bin 9
    (which lies inside the first 15 coefficients)."""
    fps = 30.0
    t = np.arange(256) / fps
    window = np.sin(2 * np.pi * 9 * (fps / 256) * t) + 10.0  # DC offset + tone
    feats = fft_features(window, 15)
    assert feats.shape == (15,)
    assert feats[0] == pytest.approx(10.0 * 256, rel=1e-6)  # DC bin
    freqs = np.fft.rfftfreq(256, d=1.0 / fps)
    peak_bin = int(np.argmax(feats[1:]) + 1)
    assert peak_bin == 9
    assert freqs[peak_bin] == pytest.approx(9 * fps / 256, abs=1e-9)


def test_normalized_psd_sums_to_one_and_excludes_dc():
    rng = np.random.default_rng(11)
    window = rng.gamma(3.0, 5.0, size=256)
    psd = normalized_psd(window)
    assert psd.size == 256 // 2  # rfft(256) has 129 bins; DC removed -> 128
    assert psd.sum() == pytest.approx(1.0, abs=1e-9)


def test_band_edges_cover_lf_mf_hf():
    freqs, masks = band_edges(256, 30.0)
    assert freqs.size == 128
    assert masks["LF"].sum() > 0 and masks["MF"].sum() > 0 and masks["HF"].sum() > 0
    lf = freqs[masks["LF"]]
    assert lf.min() >= 0.1 and lf.max() <= 0.5
    assert freqs[masks["HF"]].min() > 2.0
    # bands are disjoint and together cover everything above 0.1 Hz
    assert not (masks["LF"] & masks["MF"]).any()
    assert not (masks["MF"] & masks["HF"]).any()


def test_paired_delta_summary_bidirectional_counts():
    """Direction-neutral bands must report both n_up and n_down."""
    alert = {f"s{i:02d}": 1.0 for i in range(20)}
    fatigue = {f"s{i:02d}": 3.0 for i in range(16)}  # 16 up
    for i in range(16, 20):
        fatigue[f"s{i:02d}"] = 0.5  # 4 down
    out = paired_delta_summary(alert, fatigue, "MF", n_boot=200, seed=1)
    assert out["n_up"] == 16
    assert out["n_down"] == 4
    assert out["cohen_dz"] > 1.0  # systematic increase
    assert out["p_wilcoxon_two_sided"] < 0.01
