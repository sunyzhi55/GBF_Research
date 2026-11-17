"""Cross-subject focus-fingerprint OPERATOR (supervisor plan 20260920, step 1).

The operator maps a 30 Hz video-estimated gaze-trajectory segment to a
per-window fingerprint feature vector and a cross-subject high/low-focus
discriminant. This module is the SINGLE SOURCE OF TRUTH for the operator's
features, so compactness (T2), feature ablation (T3), boundary discovery (T8)
and cross-dataset validation (T10) all share one definition instead of
scattering features across scripts.

Feature groups (per W=256/S=128 window, the same grid as the Gamma table):
  time      : sigma, iqr, theta, k          (from gamma_params_table.csv)
  freq_abs  : abs_ULF/LF/MF/TOTAL/NOISE      (single-window periodogram band power)
  freq_frac : LF_frac, MF_frac               (normalised spectral shape, auxiliary)
  d_alert   : d_alert_abs, d_alert_norm      (distance to nearest HIGH-focus cluster
                                              centre; abs = absolute power vector,
                                              norm = L2-normalised spectral shape)
  dynamics  : fixation_dur_med, switch_rate, eye_vel_med  (optional; only present
              if a gaze-dynamics table is merged in — see focus30_gaze_dynamics.py)

Design notes
------------
* The frequency mechanism (H2'' redistribution) is DEMOTED to discussion by the
  20260920 plan; frequency features are kept ONLY as candidate operator inputs
  so the ablation (T3) can test whether they add cross-subject increment over
  the time-domain features, and D_alert is split abs/norm (T6).
* A single 256-frame window periodogram is noisy but consistent across
  conditions (same estimator as the deprecated d_min fingerprint, which reached
  20/20). Segment-level Welch averaging lives in focus30_frequency.py (demoted).
* D_alert library + standardisation use HIGH-focus windows only (no label
  leakage into the reference scale).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_freq as ff

DEFAULT_BANDS = {"ULF": (0.0, 0.1), "LF": (0.1, 0.5), "MF": (0.5, 2.0),
                 "TOTAL": (0.1, 2.0), "NOISE": (2.0, 15.0)}
DEFAULT_SPEC_BAND = (0.1, 2.0)

# "time" is the FROZEN v1.0 operator output (see OPERATOR_OUTPUT below); the other
# groups are ABLATION-ONLY candidates kept to demonstrate zero independent cross-
# subject increment — they are NOT part of the operator and NOT a claimed mechanism.
FEATURE_GROUPS: dict[str, list[str]] = {
    "time": ["sigma", "iqr", "theta", "k"],            # ← frozen v1.0 core+support+aux
    "freq_abs": ["abs_ULF", "abs_LF", "abs_MF", "abs_TOTAL", "abs_NOISE"],  # ablation-only
    "freq_frac": ["LF_frac", "MF_frac"],               # ablation-only (excluded: norm_spectral)
    "d_alert": ["d_alert_abs", "d_alert_norm"],        # ablation-only (abs=aux scalar, norm=excluded)
    "dynamics": ["fixation_dur_med", "switch_rate", "eye_vel_med"],  # not in v1.0
}
ALERT, FATIGUE = "alert", "fatigue"  # high-focus / low-focus

# ──────────────────────────────────────────────────────────────────────
# Operator v1.0 — FROZEN feature contract (supervisor feedback 20261016)
#
# The operator is a DETERMINISTIC MAP from a per-frame gaze-deviation series to
# a per-window low-dimensional statistic vector. It is NOT a classifier, NOT a
# neural net, NOT a clustering algorithm, NOT the (falsified) frequency-
# redistribution mechanism, and it uses NO individual focus baseline / label /
# re-training. The frozen v1.0 output is the time-domain deviation-distribution
# triple (Gamma shape k as an auxiliary 4th column):
#
#     O : {d_i}_{i in W}  ->  x_W = [sigma_W, IQR_W, theta_W]   (+ k_W auxiliary)
#
#   core     sigma, IQR   empirical spread / robust width   (strongest carrier)
#   support  theta        Gamma-MLE scale                   (secondary)
#   aux      k            Gamma-MLE shape                   (unstable; report only)
#
# Everything below is ABLATION-ONLY: kept in the feature table so the ablation
# can DEMONSTRATE that it carries no independent cross-subject increment, but it
# is NOT part of the v1.0 operator output and must NOT be claimed as a mechanism.
#   excluded    norm_spectral (LF_frac/MF_frac), d_alert_norm, freq band powers
#   aux scalar  d_alert_abs  (== overall-magnitude proxy; no independent claim)
# ──────────────────────────────────────────────────────────────────────
OPERATOR_CORE: tuple[str, ...] = ("sigma", "iqr")
OPERATOR_SUPPORT: tuple[str, ...] = ("theta",)
OPERATOR_AUX: tuple[str, ...] = ("k",)
OPERATOR_OUTPUT: tuple[str, ...] = OPERATOR_CORE + OPERATOR_SUPPORT + OPERATOR_AUX
OPERATOR_AUX_SCALAR: tuple[str, ...] = ("d_alert_abs",)  # report-only magnitude proxy
OPERATOR_EXCLUDED: tuple[str, ...] = (
    "LF_frac", "MF_frac", "d_alert_norm",
    "abs_ULF", "abs_LF", "abs_MF", "abs_TOTAL", "abs_NOISE",
)
# Feature groups that are ablation candidates only (never operator v1.0 output).
ABLATION_ONLY_GROUPS: tuple[str, ...] = ("freq_abs", "freq_frac", "d_alert", "dynamics")


def operator_output_columns(feat: pd.DataFrame) -> list[str]:
    """Frozen v1.0 operator output columns present in ``feat`` (core+support+aux)."""
    return [c for c in OPERATOR_OUTPUT if c in feat.columns]


# ──────────────────────────────────────────────────────────────────────
# Frozen operator core: per-window time-domain deviation-distribution stats
# ──────────────────────────────────────────────────────────────────────


def window_time_features(w: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """Atomic time-domain estimator for ONE window -> (sigma, iqr, theta, k).

    sigma : sample std (ddof=1) of the valid finite deviations
    iqr   : Q75-Q25 of the deviations (robust width)
    theta : Gamma-MLE scale (loc=0)
    k     : Gamma-MLE shape (auxiliary; unstable across subjects)

    ``valid`` is an optional per-frame boolean mask (same length as ``w``); when
    None every finite frame is used. Deterministic (no RNG). This is the SINGLE
    SOURCE OF TRUTH for the operator's time-domain core, shared by
    ``extract_operator`` (frozen v1.0) and ``drift_window_features`` (which
    appends ablation-only frequency candidates).
    """
    from analysis.gamma_window import fit_gamma_mle, window_iqr

    w = np.asarray(w, dtype=np.float64)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape == w.shape:
            w = w[valid]
    fin = w[np.isfinite(w)]
    sigma = float(np.nanstd(fin, ddof=1)) if fin.size > 1 else float("nan")
    iqr = window_iqr(w)
    k, theta, _ll, _ks, _ksp, _ninv = fit_gamma_mle(w)
    return sigma, iqr, float(theta), float(k)


def extract_operator(deviation: np.ndarray, valid: np.ndarray | None = None,
                     fs: float = 30.0, window: int = 256, stride: int = 128,
                     with_k: bool = False) -> np.ndarray:
    """FROZEN operator v1.0 (supervisor feedback 20261016, deliverable D2).

    A deterministic, label-free map from a per-frame gaze-deviation series to a
    per-window statistic matrix::

        extract_operator(deviation, valid)          -> [n_windows, 3]  (sigma, iqr, theta)
        extract_operator(deviation, valid, with_k)  -> [n_windows, 4]  (+ k auxiliary)

    Contract (advisor D2):
      * features ONLY — no classification, no clustering, no labels read;
      * no individual focus baseline / annotation / re-training;
      * deterministic — the same input yields the same output (Gamma-MLE is RNG-free);
      * degenerate windows (too few valid frames) are dropped, not NaN-padded, so
        the row count equals the number of usable windows.

    ``fs`` is accepted for signature parity and downstream window-length
    bookkeeping but does not affect the time-domain statistics (fps-independent).
    ``valid`` is an optional per-frame boolean mask (e.g. confidence>=0.5 &
    finite); when None, every finite frame counts.
    """
    from analysis.gamma_window import sliding_window_starts

    deviation = np.asarray(deviation, dtype=np.float64)
    if deviation.ndim != 1:
        deviation = deviation.ravel()
    valid_arr = None
    if valid is not None:
        valid_arr = np.asarray(valid, dtype=bool)
        if valid_arr.shape != deviation.shape:
            valid_arr = None
    min_valid = max(8, window // 2)
    rows: list[list[float]] = []
    for start in sliding_window_starts(deviation.size, window, stride):
        w = deviation[start:start + window]
        vw = valid_arr[start:start + window] if valid_arr is not None else None
        if vw is not None:
            if int(np.sum(vw & np.isfinite(w))) < min_valid:
                continue
        elif int(np.sum(np.isfinite(w))) < min_valid:
            continue
        sigma, iqr, theta, k = window_time_features(w, vw)
        rows.append([sigma, iqr, theta, k] if with_k else [sigma, iqr, theta])
    width = 4 if with_k else 3
    return np.asarray(rows, dtype=np.float64).reshape(-1, width)


# ──────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────


def default_config() -> dict:
    """Machine-read defaults; mirrors the consumed keys of focus_operator.yaml.

    NOTE: the YAML's ``input`` / ``features`` / ``output`` / ``cross_subject`` /
    ``hyperparameters`` / ``subject_inclusion`` / ``boundary`` sections are
    declarative documentation — only window / bands / spectral_vector_band /
    d_alert.k are loaded by ``load_operator_config``.
    """
    return {
        "window": {"size": 256, "stride": 128, "fps": 30.0},
        "bands": dict(DEFAULT_BANDS),
        "spectral_vector_band": list(DEFAULT_SPEC_BAND),
        "d_alert": {"k": 4, "k_range": [2, 8]},
    }


def load_operator_config(path: str | Path | None = None) -> dict:
    """Load configs/focus_operator.yaml, falling back to defaults.

    Only the fields the operator code needs are pulled out; the YAML carries
    extra human-readable documentation that is ignored here.
    """
    cfg = default_config()
    if path is None:
        return cfg
    path = Path(path)
    if not path.exists():
        return cfg
    try:
        import yaml
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return cfg
    op = raw.get("operator", raw)
    win = op.get("window", {})
    cfg["window"] = {"size": int(win.get("size", 256)), "stride": int(win.get("stride", 128)),
                     "fps": float(win.get("fps", 30.0))}
    bands = op.get("bands")
    if isinstance(bands, dict):
        cfg["bands"] = {k: (float(v[0]), float(v[1])) for k, v in bands.items()}
    svb = op.get("spectral_vector_band")
    if isinstance(svb, (list, tuple)) and len(svb) == 2:
        cfg["spectral_vector_band"] = [float(svb[0]), float(svb[1])]
    da = op.get("d_alert", {})
    cfg["d_alert"] = {"k": int(da.get("k", 4)),
                      "k_range": [int(x) for x in da.get("k_range", [2, 8])]}
    return cfg


def load_subject_inclusion(csv_path: str | Path) -> list[str] | None:
    """Read included_subjects.csv (state-manipulation output) -> subject id list.

    Returns None if the file is absent (caller then uses the full sample).
    Accepts an 'id' or 'subject_id' column and an optional 'included_in_main'
    boolean filter; ids are zero-padded to width 2.
    """
    path = Path(csv_path)
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str)
    col = "id" if "id" in df.columns else ("subject_id" if "subject_id" in df.columns else df.columns[0])
    ids = df[col].astype(str).str.zfill(2)
    if "included_in_main" in df.columns:
        keep = df["included_in_main"].astype(str).str.lower().isin(["true", "1", "yes"])
        ids = ids[keep]
    return sorted(set(ids.tolist()))


# ──────────────────────────────────────────────────────────────────────
# Per-window frequency features (single-window periodogram)
# ──────────────────────────────────────────────────────────────────────


def window_periodogram(w: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """One-sided periodogram of a single window (Hann, mean-removed).

    Scaling matches scipy Welch so window-level and segment-level powers are
    comparable. Returns (freqs, psd) or (None, None) for degenerate windows.
    """
    w = np.asarray(w, dtype=np.float64)
    w = w[np.isfinite(w)]
    n = w.size
    if n < 8 or np.ptp(w) <= 0:
        return None, None
    w = w - w.mean()
    win = np.hanning(n)
    spec = np.fft.rfft(w * win)
    psd = (np.abs(spec) ** 2) / (fs * float(np.sum(win ** 2)))
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, psd


def window_freq_features(w: np.ndarray, fs: float, bands: dict, spec_band) -> tuple[dict, np.ndarray | None]:
    """Absolute band powers + normalised fractions + the 0.1-2 Hz spectral vector."""
    freqs, psd = window_periodogram(w, fs)
    if freqs is None:
        return {}, None
    feats: dict[str, float] = {}
    for name, (lo, hi) in bands.items():
        feats[f"abs_{name}"] = ff.band_abs_power(freqs, psd, lo, hi)
    total = feats.get("abs_TOTAL", ff.band_abs_power(freqs, psd, *bands.get("TOTAL", (0.1, 2.0))))
    feats["LF_frac"] = float(feats["abs_LF"] / total) if total and total > 0 else float("nan")
    feats["MF_frac"] = float(feats["abs_MF"] / total) if total and total > 0 else float("nan")
    m = ff.band_mask(freqs, *spec_band)
    spec = psd[m] if m.any() else None
    return feats, spec


def drift_window_features(drift: np.ndarray, window_size: int, stride: int, fs: float,
                          bands: dict, spec_band, meta: dict) -> tuple[list[dict], list[np.ndarray]]:
    """Compute time-domain (Gamma) + frequency features for every sliding window
    of a raw 1-D drift series. Used where no precomputed Gamma table exists
    (e.g. GAIPAT cross-dataset), keeping the operator's window-feature
    computation in one place. ``meta`` carries identifier columns copied into
    each row. Returns (rows, spectral_vectors).
    """
    from analysis.gamma_window import sliding_window_starts

    drift = np.asarray(drift, dtype=np.float64)
    rows: list[dict] = []
    specs: list[np.ndarray] = []
    for wi, start in enumerate(sliding_window_starts(drift.size, window_size, stride)):
        w = drift[start : start + window_size]
        fin = w[np.isfinite(w)]
        if fin.size < max(8, window_size // 2):
            continue
        ff_feats, spec = window_freq_features(w, fs, bands, spec_band)
        if spec is None:
            continue
        sigma, iqr, theta, k = window_time_features(w)  # frozen v1.0 time core (single source of truth)
        row = dict(meta)
        row.update({
            "window_idx": wi, "window_start": start,
            "sigma": sigma, "iqr": iqr, "theta": theta, "k": k,
        })
        row.update(ff_feats)
        rows.append(row)
        specs.append(spec)
    return rows, specs


# ──────────────────────────────────────────────────────────────────────
# Assemble the unified per-window operator feature table
# ──────────────────────────────────────────────────────────────────────


def assemble_window_features(gamma_df: pd.DataFrame, frame_store: dict, window_size: int,
                             fs: float, bands: dict, spec_band) -> tuple[pd.DataFrame, np.ndarray]:
    """Join the Gamma time-domain table with per-window frequency features.

    Each gamma row is aligned to its raw drift window via ``window_start`` in
    ``frame_store['{subj}_{task}_{state}']``. Returns (feature DataFrame,
    spectral-vector matrix [n_windows, n_bins]).
    """
    rows: list[dict] = []
    specs: list[np.ndarray] = []
    for r in gamma_df.itertuples(index=False):
        key = f"{r.subject_id}_{r.task_type}_{r.state}"
        drift = frame_store.get(key)
        if drift is None:
            continue
        start = int(r.window_start)
        w = drift[start : start + window_size]
        if w.size < window_size:
            continue
        ff_feats, spec = window_freq_features(w, fs, bands, spec_band)
        if spec is None:
            continue
        row = {
            "subject_id": r.subject_id, "task_type": r.task_type, "state": r.state,
            "window_idx": int(r.window_idx), "window_start": start,
            "sigma": getattr(r, "std_dev", np.nan), "iqr": getattr(r, "iqr", np.nan),
            "theta": getattr(r, "theta_hat", np.nan), "k": getattr(r, "k_hat", np.nan),
        }
        row.update(ff_feats)
        rows.append(row)
        specs.append(spec)
    feat = pd.DataFrame(rows)
    spec_mat = np.stack(specs) if specs else np.zeros((0, 0))
    return feat, spec_mat


def add_d_alert(feat: pd.DataFrame, spec_abs: np.ndarray, k: int = 4, seed: int = 42) -> pd.DataFrame:
    """Add d_alert_abs and d_alert_norm (T6 decomposition).

    abs  : distance in the standardised ABSOLUTE 0.1-2 Hz power vector space
           (driven by overall power inflation).
    norm : distance in the L2-NORMALISED spectral-SHAPE space (overall size
           removed) — tests whether D_alert carries shape information beyond
           "everything got bigger".
    Library + standardisation use HIGH-focus windows only.
    """
    n = len(feat)
    if spec_abs.shape[0] != n or n == 0 or spec_abs.ndim != 2 or spec_abs.shape[1] == 0:
        feat["d_alert_abs"] = np.nan
        feat["d_alert_norm"] = np.nan
        return feat
    high = (feat["state"] == ALERT).to_numpy()
    if high.sum() < max(k, 2):
        feat["d_alert_abs"] = np.nan
        feat["d_alert_norm"] = np.nan
        return feat
    eps = 1e-12
    spec_norm = spec_abs / (np.linalg.norm(spec_abs, axis=1, keepdims=True) + eps)
    for variant, mat in (("abs", spec_abs), ("norm", spec_norm)):
        ref = mat[high]
        z = ff.standardize_with_reference(mat, ref)
        centers = ff.d_alert_library(z[high], k=k, seed=seed)
        feat[f"d_alert_{variant}"] = ff.d_alert_distances(z, centers)
    return feat


def build_operator_features(gamma_path: str | Path, npz_path: str | Path,
                            cfg: dict | None = None, include_subjects: list[str] | None = None,
                            seed: int = 42) -> pd.DataFrame:
    """Full operator pass: gamma table + frame deviations -> unified features.

    ``include_subjects`` restricts to a subject list (e.g. the n=19 main
    analysis); None keeps the full sample.
    """
    cfg = cfg or default_config()
    gamma = pd.read_csv(gamma_path, dtype={"subject_id": str})
    if include_subjects is not None:
        gamma = gamma[gamma["subject_id"].isin(include_subjects)]
    if gamma.empty:
        return pd.DataFrame()
    with np.load(npz_path) as z:
        store = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    win = cfg["window"]
    feat, spec = assemble_window_features(gamma, store, int(win["size"]), float(win["fps"]),
                                          cfg["bands"], tuple(cfg["spectral_vector_band"]))
    if feat.empty:
        return feat
    feat = add_d_alert(feat, spec, k=int(cfg["d_alert"]["k"]), seed=seed)
    return feat


def feature_columns(feat: pd.DataFrame, groups: list[str]) -> list[str]:
    """Existing columns for the requested feature groups (drops absent groups)."""
    cols: list[str] = []
    for g in groups:
        for c in FEATURE_GROUPS.get(g, []):
            if c in feat.columns and c not in cols:
                cols.append(c)
    return cols


def available_groups(feat: pd.DataFrame) -> list[str]:
    return [g for g in FEATURE_GROUPS if any(c in feat.columns for c in FEATURE_GROUPS[g])]


def all_feature_columns(feat: pd.DataFrame) -> list[str]:
    """Every operator feature column present in the table, in FEATURE_GROUPS order."""
    return feature_columns(feat, list(FEATURE_GROUPS))


def resolve_subsets(feat: pd.DataFrame, subsets: dict[str, list[str]],
                    raw_keys: frozenset[str] = frozenset()) -> dict[str, list[str]]:
    """Subset specs -> explicit column lists. Names in ``raw_keys`` already name
    feature-table columns; every other value is read as a list of group keys."""
    resolved: dict[str, list[str]] = {}
    for name, specs in subsets.items():
        cols = [c for c in specs if c in feat.columns] if name in raw_keys \
            else feature_columns(feat, specs)
        cols = [c for c in cols if c in feat.columns]
        if cols:
            resolved[name] = cols
    return resolved


def ablation_subsets(feat: pd.DataFrame, base: dict[str, list[str]]) -> dict[str, list[str]]:
    """Complete an ablation grid so NO available feature is left untested.

    ``base`` values must already be resolved column lists (each script keeps its own
    subset naming). Appended automatically: one subset per available feature
    (single-feature attribution) and one leave-one-group-out subset per feature
    group present in the table (backward elimination). Shared by the FatigueGuard
    ablation/compactness and the GAIPAT cross-dataset scripts so the three grids
    stay identical in scope.
    """
    out = {name: list(cols) for name, cols in base.items() if cols}
    available = all_feature_columns(feat)
    for col in available:
        out.setdefault(col, [col])
    for group, group_cols in FEATURE_GROUPS.items():
        dropped = set(group_cols) & set(available)
        keep = [c for c in available if c not in dropped]
        if dropped and keep and keep != available:
            out[f"all_minus_{group}"] = keep
    return out
