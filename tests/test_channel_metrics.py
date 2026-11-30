"""Synthetic tests for the shared channel layer and the merged experiments.

Covers the pieces that survived the 2026-11-28 consolidation:

* ``analysis/channel_metrics.py`` — LOSO / direction / compactness batteries that
  the matched-grid channel comparison still uses;
* ``experiments/channels.py`` — the facial / eye / gbf builders and feature sets
  (separability and MMD batteries were removed from here);
* ``experiments/separability.py`` — the two named conventions must produce two
  *different* SR values from the same points (that is the whole reason the column
  exists), and both must be reproducible from the same input table;
* ``experiments/mmd.py`` — the channel rows carry ``channel`` / ``pool`` / ``grid``
  labels so the old battery table is representable in the merged one.

CPU-only, no real data needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from analysis import channel_metrics as cm  # noqa: E402
from analysis.experiments import channels as cc  # noqa: E402
from analysis.experiments import mmd as mmd_exp  # noqa: E402
from analysis.experiments import separability as sep_exp  # noqa: E402


def _df(separable=True, n_subj=6, n_win=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(1, n_subj + 1):
        for state, shift in [("alert", 0.0), ("fatigue", 200.0 if separable else 0.0)]:
            for w in range(n_win):
                rows.append({
                    "subject_id": f"{i:02d}", "task_type": "easy", "state": state,
                    "sigma": 100.0 + shift + rng.normal(0, 5),
                    "iqr": 120.0 + shift * 0.5 + rng.normal(0, 6),
                    "theta": 50.0 + shift * 0.2 + rng.normal(0, 4),
                    "k": 5.0 + rng.normal(0, 1),
                    "mean_occ": 0.38 + (0.08 if state == "fatigue" else 0.0) + rng.normal(0, 0.01),
                    "perclos_50": 0.07 + (0.13 if state == "fatigue" else 0.0) + rng.normal(0, 0.02),
                    "blink_rate_ge100ms_per_min": 25.0 + rng.normal(0, 3),
                    "closure_dur_per_min_ge500ms_s": 0.0 if rng.random() < 0.5 else 1.0,
                })
    df = pd.DataFrame(rows)
    df["task_type"] = ["easy" if i % 2 == 0 else "hard" for i in range(len(df))]
    return df


# ── shared batteries (unchanged behaviour after the split) ──────────────────

def test_loso_battery_separable_vs_not():
    d = cm.prepare(_df(), ["sigma", "iqr", "theta", "k"], None)
    assert cm.loso_battery(d, ["sigma", "iqr", "theta", "k"], n_boot=200)["macro_acc"] > 0.9
    d0 = cm.prepare(_df(separable=False), ["sigma", "iqr", "theta", "k"], None)
    assert cm.loso_battery(d0, ["sigma", "iqr", "theta", "k"], n_boot=200)["macro_acc"] < 0.7


def test_direction_and_sparse_flag():
    d = cm.prepare(_df(), cm.CHANNELS["eye"][0], None)
    rec = cm.direction_battery(d, cm.CHANNELS["eye"][0])
    assert rec["mean_occ"]["n_positive"] == 6
    assert rec["blink_rate_ge100ms_per_min"]["zero_delta_frac"] >= 0


def test_compactness_separable():
    d = cm.prepare(_df(), ["sigma", "iqr"], None)
    block = cm.compactness_battery(d, ["sigma", "iqr"])
    assert block["fisher"] > 1
    assert block["loso_centroid_acc"] > 0.9


def test_keep_set_filters():
    d = cm.prepare(_df(n_subj=6), ["sigma", "iqr"], {"01", "02", "03", "04"})
    assert d["subject_id"].nunique() == 4


def test_feature_sets_use_explicit_channel_names():
    # "all" collided with the 13-D ablation set; the channel sets are now explicit
    assert list(cc.feature_sets("gbf")) == ["gbf_time"]
    assert list(cc.feature_sets("facial")) == ["facial_pc12"]
    assert "eye_all4" in cc.feature_sets("eye")


# ── separability: both conventions, from the same points ───────────────────

def _sep_points(df, agg):
    hi, lo, n_hi, n_lo = sep_exp.subject_points(df, ["sigma", "iqr"], "all", agg)
    assert hi is not None and n_hi >= 3
    return hi, lo


def test_separability_conventions_both_detected_but_differ():
    df = _df()
    hi_m, lo_m = _sep_points(df, "mean")
    hi_d, lo_d = _sep_points(df, "median")

    frozen = sep_exp.separation_or_nan(*sep_exp.apply_unit(hi_m, lo_m, "natural"), 0.95, 200, 42)
    battery = sep_exp.separation_or_nan(*sep_exp.apply_unit(hi_d, lo_d, "pooled_z"), 0.95, 200, 42)

    assert frozen["SR"] > 3 and battery["SR"] > 3          # both see the separation
    assert frozen["SR"] != battery["SR"]                    # but they are not the same number
    assert frozen["SR_perm_p"] < 0.05


def test_apply_unit_scaling_is_monotone_in_axis_scale():
    hi = np.array([[0.0, 0.0], [1.0, 0.0]])
    lo = np.array([[0.0, 10.0], [1.0, 10.0]])
    # widening one axis by z-scoring must change the Euclidean geometry
    z_hi, z_lo = sep_exp.apply_unit(hi, lo, "pooled_z")
    raw = sep_exp.separation_or_nan(hi, lo, 0.95, 100, 42)["SR"]
    scaled = sep_exp.separation_or_nan(z_hi, z_lo, 0.95, 100, 42)["SR"]
    assert np.isfinite(raw) and np.isfinite(scaled)
    assert raw != scaled


# ── MMD: the merged table must carry channel / pool / grid ─────────────────

def test_mmd_channel_rows_carry_labels():
    df = _df()
    cols = ["mean_occ", "perclos_50"]
    X = df[cols].to_numpy(float)
    y = (df["state"] == "fatigue").to_numpy(int)
    s = df["subject_id"].to_numpy()
    rows, summ = mmd_exp.mmd_for_matrix(X, y, s, "eye_all4", "FatigueGuard", "all",
                                        ",".join(cols), 42, pool=1000,
                                        channel="eye", grid="w256s128")
    assert rows and summ
    assert all(r["channel"] == "eye" and r["pool"] == 1000 and r["grid"] == "w256s128"
               for r in rows)
    lo = next(r for r in summ if r["state"] == 1)
    assert lo["sep_mean"] > 1


def test_build_facial_synthetic_jsonl(tmp_path):
    import json
    rng = np.random.default_rng(0)
    for i in range(1, 5):
        for label, shift in [("alert", 0.0), ("sleep", 50.0)]:
            p = tmp_path / f"{i:02d}_easy_{label}.jsonl"
            with open(p, "w", encoding="utf-8") as f:
                for t in range(600):
                    lm = [[float(x + shift + rng.normal(0, 1)), float(y + rng.normal(0, 1))]
                          for x, y in (rng.uniform(0, 100, 2) for _ in range(35))]
                    f.write(json.dumps({"frame_idx": t, "confidence": 0.99,
                                        "facial_landmark_35": lm}) + "\n")
    df = cc.build_facial(tmp_path, 256, 128, 70, 42)
    assert len(df) > 0
    assert {"pc1", "pc2", "state", "subject_id"}.issubset(df.columns)
    assert set(df["state"]) == {"alert", "fatigue"}
    block = cm.loso_battery(cm.prepare(df, ["pc1", "pc2"], None), ["pc1", "pc2"], n_boot=200)
    assert block["macro_acc"] > 0.8
