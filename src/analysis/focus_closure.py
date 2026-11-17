"""Per-frame eye-closure detection and closure-aware window features (T11b).

Pure functions for the per-window NO-EYE-CLOSURE sensitivity (supervisor 20261016,
D4). The orchestration lives in ``scripts/focus30_closure_sensitivity.py``.

Closure definition (validated against the upstream eye-metrics preprocessing,
corr ~0.98 vs per-segment perclos_50 / mean_occ):

    ear     = mean(ear_r, ear_l)                    per-frame eye aspect ratio
    ear_ref = mean(iris_d_ref / eye_w_ref)          per-subject stored open-eye ref
    occ     = clip(1 - ear / ear_ref, 0, 1)         per-frame occlusion
    closed  = occ >= 0.5                            (PERCLOS-50 convention)

Frame alignment: the eye signal is on the 30 fps VIDEO grid (N frames) while the
gaze deviation is on the JSONL grid (N-1). The +1 offset is resolved data-driven
(``select_offset``): closed-eye frames make the video gaze estimate jump, so the
correct offset maximises mean(deviation | closed) - mean(deviation | open).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import focus_operator as fo
from analysis.gamma_window import sliding_window_starts

ALERT, FATIGUE = "alert", "fatigue"
OCC_THRESHOLD = 0.5          # PERCLOS-50 convention
LOW_CLOSURE_FRAC = 0.05      # relaxed "near-closure-free" window cut


def eye_occlusion(ear_r: np.ndarray, ear_l: np.ndarray,
                  iris_d_ref: np.ndarray, eye_w_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-frame (occ, closed, ear_ref) from EAR channels + stored open-eye reference."""
    ear = np.nanmean(np.stack([np.asarray(ear_r, float), np.asarray(ear_l, float)]), axis=0)
    ear_ref = float(np.mean(np.asarray(iris_d_ref, float) / np.asarray(eye_w_ref, float)))
    occ = np.clip(1.0 - ear / ear_ref, 0.0, 1.0)
    closed = occ >= OCC_THRESHOLD
    return occ, closed, ear_ref


def select_offset(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[int, dict[int, float]]:
    """Pick the video->JSONL frame offset (0 or 1) data-driven.

    ``pairs`` = list of (drift, closed_full) with len(closed_full) == len(drift)+1.
    Returns (best_offset, {offset: mean closed-open deviation separation}).
    """
    sep: dict[int, list[float]] = {0: [], 1: []}
    for drift, closed in pairs:
        Ld = drift.size
        for o in (0, 1):
            c = closed[o:o + Ld]
            if c.sum() < 5 or (~c).sum() < 5:
                continue
            sep[o].append(float(drift[c].mean() - drift[~c].mean()))
    means = {o: (float(np.mean(v)) if v else -np.inf) for o, v in sep.items()}
    return max(means, key=means.get), means


def window_closure_rows(drift: np.ndarray, closed: np.ndarray, offset: int,
                        subject_id: str, task_type: str, state: str,
                        window: int, stride: int) -> list[dict]:
    """Per-window closure fraction + sigma/IQR with closures removed (open frames).

    ``sigma_allframe`` uses every frame (reproduces the main analysis); the
    ``*_openframe`` columns recompute the operator's time core on OPEN frames only
    (``window_time_features(w, valid=open_mask)``), i.e. closures contribute nothing.
    """
    drift = np.asarray(drift, dtype=np.float64)
    Ld = drift.size
    c = np.asarray(closed, dtype=bool)[offset:offset + Ld]
    open_mask = ~c
    rows = []
    for wi, start in enumerate(sliding_window_starts(Ld, window, stride)):
        w = drift[start:start + window]
        om = open_mask[start:start + window]
        fin = np.isfinite(w)
        if fin.sum() < max(8, window // 2):
            continue
        n_open = int((om & fin).sum())
        s_all, i_all, t_all, k_all = fo.window_time_features(w)
        if n_open >= max(8, window // 2):
            s_open, i_open, t_open, k_open = fo.window_time_features(w, valid=om)
        else:
            s_open = i_open = t_open = k_open = float("nan")
        closure_frac = 1.0 - float(om.mean())
        rows.append({
            "subject_id": subject_id, "task_type": task_type, "state": state,
            "window_idx": wi, "window_start": start, "n_frames": int(w.size),
            "n_open_frames": n_open, "closure_frac": closure_frac,
            "no_closure_window": closure_frac == 0.0,
            "low_closure_window": closure_frac < LOW_CLOSURE_FRAC,
            "sigma_allframe": s_all, "iqr_allframe": i_all,
            "theta_allframe": t_all, "k_allframe": k_all,
            "sigma_openframe": s_open, "iqr_openframe": i_open,
            "theta_openframe": t_open, "k_openframe": k_open,
        })
    return rows


def per_subject_delta(win: pd.DataFrame, value_col: str, window_filter: str | None) -> pd.DataFrame:
    """Per-subject delta = median(low) - median(high) of ``value_col`` over windows."""
    rows = []
    for (subj, state), g in win.groupby(["subject_id", "state"]):
        d = g if window_filter is None else g[g[window_filter]]
        rows.append({"subject_id": subj, "state": state,
                     "value": float(d[value_col].median()) if len(d) and d[value_col].notna().any() else np.nan,
                     "n_windows": int(len(d))})
    med = pd.DataFrame(rows)
    hi = med[med.state == ALERT].set_index("subject_id")
    lo = med[med.state == FATIGUE].set_index("subject_id")
    common = hi.index.intersection(lo.index)
    out = pd.DataFrame({"subject_id": common,
                        "sigma_high": hi.loc[common, "value"].to_numpy(),
                        "sigma_low": lo.loc[common, "value"].to_numpy(),
                        "n_windows_high": hi.loc[common, "n_windows"].to_numpy(),
                        "n_windows_low": lo.loc[common, "n_windows"].to_numpy()})
    out["delta"] = out["sigma_low"] - out["sigma_high"]
    return out


def group_permutation_p(win: pd.DataFrame, value_col: str, window_filter: str | None,
                        n_perm: int, seed: int) -> dict:
    """Group delta = mean over subjects of (mean low-window - mean high-window);
    permute state labels within each subject across its windows (one-tailed upper)."""
    d = win if window_filter is None else win[win[window_filter]]
    d = d.dropna(subset=[value_col])
    by_subj = {s: (g.loc[g.state == ALERT, value_col].to_numpy(),
                   g.loc[g.state == FATIGUE, value_col].to_numpy())
               for s, g in d.groupby("subject_id")}
    by_subj = {s: v for s, v in by_subj.items() if v[0].size >= 2 and v[1].size >= 2}
    if not by_subj:
        return {"group_delta": float("nan"), "p_one_tailed": float("nan"), "n_subjects": 0}
    obs = float(np.mean([v[1].mean() - v[0].mean() for v in by_subj.values()]))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        means = []
        for v in by_subj.values():
            hi, lo = v
            pooled = np.concatenate([hi, lo]); n_hi = hi.size
            idx = rng.permutation(pooled.size)
            means.append(pooled[idx[n_hi:]].mean() - pooled[idx[:n_hi]].mean())
        if float(np.mean(means)) >= obs:
            count += 1
    return {"group_delta": obs, "p_one_tailed": float((1 + count) / (1 + n_perm)),
            "n_subjects": len(by_subj)}


def sign_test_p(n_pos: int, n: int) -> float:
    """One-sided binomial p that >= n_pos of n subjects show delta>0 under H0 p=0.5."""
    from scipy.stats import binom
    return float(binom.sf(n_pos - 1, n, 0.5)) if n else float("nan")


# ──────────────────────────────────────────────────────────────────────
# Valid-frame check: are closed-eye frames counted as valid? (D4 核查)
# ──────────────────────────────────────────────────────────────────────


def _grp_stats(conf: np.ndarray, dev: np.ndarray, valid: np.ndarray) -> dict:
    n = int(valid.size)
    cm, dm = conf.astype(float), dev.astype(float)
    conf_fin = cm[np.isfinite(cm)]
    dev_fin = dm[np.isfinite(dm)]
    return {
        "n_frames": n,
        "valid_fraction": float(valid.mean()) if n else float("nan"),
        "conf_present_fraction": float(np.isfinite(cm).mean()) if n else float("nan"),
        "conf_median": float(np.median(conf_fin)) if conf_fin.size else float("nan"),
        "conf_iqr": float(np.percentile(conf_fin, 75) - np.percentile(conf_fin, 25)) if conf_fin.size > 1 else float("nan"),
        "conf_min": float(conf_fin.min()) if conf_fin.size else float("nan"),
        "conf_max": float(conf_fin.max()) if conf_fin.size else float("nan"),
        "conf_ge_thr_fraction": float((conf_fin >= 0.5).mean()) if conf_fin.size else float("nan"),
        "dev_finite_fraction": float(np.isfinite(dm).mean()) if n else float("nan"),
        "dev_median_px": float(np.median(dev_fin)) if dev_fin.size else float("nan"),
    }


def closed_eye_validity_check(conf: np.ndarray, dev: np.ndarray, valid: np.ndarray,
                              closed: np.ndarray, offset: int = 0) -> dict:
    """Split per-frame validity / confidence / finiteness by closed vs open eye.

    ``conf``/``dev``/``valid`` are on the JSONL grid (length L); ``closed`` is on the
    30 fps VIDEO grid (length L+1) and is aligned with ``offset``. Answers the
    supervisor's D4 question "为什么有效帧 100%？闭眼帧是否被算作有效？" by reporting,
    for closed-eye frames specifically: valid=1 fraction, confidence median/IQR,
    finite-coordinate fraction. The ``_diagnostic`` block explains a valid_ratio of
    1.000: the upstream rule ``conf_ok = (not isfinite(c)) or (c>=thr)`` treats a
    MISSING confidence as a PASS, so a high missing-confidence fraction is the reason.
    """
    conf = np.asarray(conf, float); dev = np.asarray(dev, float); valid = np.asarray(valid, bool)
    L = valid.size
    c = np.asarray(closed, bool)[offset:offset + L]
    out = {}
    for grp, mask in (("closed_eye", c), ("open_eye", ~c)):
        if mask.sum() == 0:
            out[grp] = {"n_frames": 0}
            continue
        out[grp] = _grp_stats(conf[mask], dev[mask], valid[mask])
    out["_diagnostic"] = {
        "n_frames": int(L),
        "valid_fraction_overall": float(valid.mean()) if L else float("nan"),
        "missing_confidence_fraction": float((~np.isfinite(conf)).mean()) if L else float("nan"),
        "valid_frames_passing_conf_only_because_missing": int((valid & ~np.isfinite(conf)).sum()),
        "note": ("conf_ok=(not isfinite(c)) or (c>=0.5): a MISSING confidence is treated as PASS. "
                 "If missing_confidence_fraction is high, that is WHY valid_ratio==1.000; closed-eye "
                 "frames are counted valid because the gaze estimator still outputs a finite point."),
    }
    return out


def closed_eye_deviation_check(dev: np.ndarray, closed: np.ndarray, offset: int = 0) -> dict:
    """Locally-computable subset of the validity check (no per-frame confidence).

    Uses the extracted drift (frame_deviations.npz) + the video-grid closed flag to
    report, for closed vs open frames: finite-deviation fraction and the deviation
    distribution. This is what can be verified WITHOUT the raw JSONL; the confidence
    distribution requires the server run of ``focus30_validity.py --signals-dir``.
    """
    dev = np.asarray(dev, float)
    L = dev.size
    c = np.asarray(closed, bool)[offset:offset + L]
    out = {}
    for grp, mask in (("closed_eye", c), ("open_eye", ~c)):
        if mask.sum() == 0:
            out[grp] = {"n_frames": 0}
            continue
        d = dev[mask]; df = d[np.isfinite(d)]
        out[grp] = {
            "n_frames": int(mask.sum()),
            "dev_finite_fraction": float(np.isfinite(d).mean()),
            "dev_median_px": float(np.median(df)) if df.size else float("nan"),
            "dev_iqr_px": float(np.percentile(df, 75) - np.percentile(df, 25)) if df.size > 1 else float("nan"),
            "dev_mean_px": float(df.mean()) if df.size else float("nan"),
        }
    return out
