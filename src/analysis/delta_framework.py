"""Subject-baseline delta framework (plan v3, supervisor 20260831).

The core analysis unit of experiments 2/3/5:

  baseline_m(i)  = median( m_w | w in participant i's ALERT windows )
  Δm_w           = m_w − baseline_m(i)          (per window, both states)
  Δm_median(i)   = median( Δm_w | w in i's FATIGUE windows )

  * H1 (experiment 2): group-level paired test on the per-subject ALERT
    medians vs FATIGUE medians (θ expected to rise; p<0.001, d_z>1.5).
  * H2 (experiment 2): direction consistency — share of participants with
    Δθ_median > 0 (criterion ≥ 18/20).
  * facial negative control (experiment 3): the identical pipeline on the
    facial PCA scores (ΔPC1/ΔPC2), expected direction consistency < 60%.
  * LOSO classifier (experiment 5): per-window Δ feature vector
    [Δθ, Δσ, ΔIQR, Δk] with window-level state labels.

All windows are taken from the per-window Gamma parameter table
(``gamma_params_table.csv`` produced by the extraction scripts).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps

# metric name -> column in gamma_params_table.csv / facial PCA csv
METRIC_COLUMNS = {
    "theta": "theta_hat",
    "sigma": "std_dev",
    "iqr": "iqr",
    "k": "k_hat",
    "pc1": "pc1",
    "pc2": "pc2",
}

ALERT, FATIGUE = "alert", "fatigue"


def _filter_mode(df, task_mode: str, mode_column: str):
    sub = df
    if mode_column == "task_type":
        if task_mode not in ("all", "both", "all_tasks"):
            sub = sub[sub[mode_column] == task_mode]
    else:  # explicit task_mode column (aggregated tables)
        sub = sub[sub[mode_column] == task_mode]
    return sub


def subject_baselines(
    df,
    task_mode: str,
    metrics: tuple[str, ...] = ("theta", "sigma", "iqr", "k"),
    mode_column: str = "task_type",
    value_col: str | None = None,
) -> dict[str, dict[str, float]]:
    """Per-subject ALERT-window medians for each metric.

    Returns ``{subject_id: {metric: median}}`` for subjects that have at
    least one alert window under the given task mode.
    """
    value_col = value_col or "value"
    sub = _filter_mode(df, task_mode, mode_column)
    alert = sub[sub["state"] == ALERT]
    out: dict[str, dict[str, float]] = {}
    for subj, grp in alert.groupby("subject_id"):
        out[subj] = {
            m: float(np.nanmedian(grp[METRIC_COLUMNS[m]])) for m in metrics
        }
    return out


def delta_windows(
    df,
    task_mode: str,
    metrics: tuple[str, ...] = ("theta", "sigma", "iqr", "k"),
    mode_column: str = "task_type",
) -> "np.ndarray | None":
    """Build the per-window Δ feature matrix relative to subject baselines.

    Alert windows receive their own within-alert deltas (baseline sampled
    from the same state); Fatigue windows the alert-referenced deltas.
    Returns ``None`` when no usable baselines exist.

    Output layout: (features [n_windows, n_metrics], labels [n_windows]
    (0=alert, 1=fatigue), subject ids [n_windows], metric names).
    """
    sub = _filter_mode(df, task_mode, mode_column)
    sub = sub.dropna(subset=[METRIC_COLUMNS[m] for m in metrics])
    baselines = subject_baselines(df, task_mode, metrics, mode_column)
    if not baselines:
        return None

    feats, labels, subjects = [], [], []
    for row in sub.itertuples(index=False):
        b = baselines.get(row.subject_id)
        if b is None:
            continue  # fatigue windows of a subject without alert data
        feats.append([getattr(row, METRIC_COLUMNS[m]) - b[m] for m in metrics])
        labels.append(0 if row.state == ALERT else 1)
        subjects.append(row.subject_id)
    if not feats:
        return None
    return (
        np.asarray(feats, dtype=np.float64),
        np.asarray(labels, dtype=np.int64),
        np.asarray(subjects),
        tuple(metrics),
    )


@dataclass
class DeltaChannelResult:
    metric: str
    task_mode: str
    channel: str
    n_subjects: int
    baseline_median_of_medians: float  # group-level Alert θ (median of subject medians)
    fatigue_median_of_medians: float  # group-level Fatigue θ
    p_wilcoxon_two_sided: float  # paired test, subject-level medians
    p_wilcoxon_one_sided: float  # in the expected direction
    dz_aligned: float  # positive = expected direction (θ↑)
    dz_ci: tuple[float, float]
    p_single_sample: float  # one-sample Wilcoxon on per-subject Δ medians (>0)
    delta_median_of_medians: float  # group-level Δθ (median across subjects)
    delta_group_ci: tuple[float, float]  # bootstrap CI over subjects
    n_consistent: int  # subjects with Δ median > 0
    consistency: float
    n_direction_testable: int  # subjects with both states present
    gate_h1: str = "n/a"
    gate_h2: str = "n/a"
    gate: str = "n/a"  # facial: expected-no-consistency gate
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "metric": self.metric,
            "task_mode": self.task_mode,
            "channel": self.channel,
            "n_subjects": self.n_subjects,
            "alert_median_of_medians": self.baseline_median_of_medians,
            "fatigue_median_of_medians": self.fatigue_median_of_medians,
            "p_wilcoxon_two_sided": self.p_wilcoxon_two_sided,
            "p_wilcoxon_one_sided": self.p_wilcoxon_one_sided,
            "cohen_dz_aligned": self.dz_aligned,
            "dz_ci_low": self.dz_ci[0],
            "dz_ci_high": self.dz_ci[1],
            "p_single_sample": self.p_single_sample,
            "delta_median_of_medians": self.delta_median_of_medians,
            "delta_group_ci_low": self.delta_group_ci[0],
            "delta_group_ci_high": self.delta_group_ci[1],
            "n_consistent": self.n_consistent,
            "consistency": self.consistency,
            "n_direction_testable": self.n_direction_testable,
            "gate_h1": self.gate_h1,
            "gate_h2": self.gate_h2,
            "gate": self.gate,
            **self.extra,
        }


def bootstrap_median_ci(
    values: np.ndarray,
    n_boot: int = 5000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI of the median."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = np.median(values[rng.integers(0, values.size, size=(n_boot, values.size))], axis=1)
    alpha = (1 - ci) / 2
    lo, hi = np.percentile(stats, [100 * alpha, 100 * (1 - alpha)])
    return (float(lo), float(hi))


def delta_channel_analysis(
    df,
    task_mode: str,
    channel: str,
    metrics: tuple[str, ...],
    expected_directions: dict[str, str] | None = None,
    n_boot: int = 5000,
    n_boot_subject: int = 2000,
    seed: int = 42,
    mode_column: str = "task_type",
) -> tuple[list[DeltaChannelResult], "object"]:
    """Run the full Δ framework for one channel under one task mode.

    Returns (per-metric results, per-subject summary DataFrame with the
    Δ medians and bootstrap CIs used by the forest plot).
    """
    import pandas as pd

    expected_directions = expected_directions or {}
    sub = _filter_mode(df, task_mode, mode_column).dropna(
        subset=[METRIC_COLUMNS[m] for m in metrics]
    )
    baselines = subject_baselines(df, task_mode, metrics, mode_column)
    subjects = sorted(set(sub["subject_id"]) & set(baselines.keys()))
    if len(subjects) < 3:
        return [], pd.DataFrame()

    # per-subject state medians + Δ medians
    alert_medians: dict[str, dict[str, float]] = {s: {} for s in subjects}
    fatigue_medians: dict[str, dict[str, float]] = {s: {} for s in subjects}
    delta_medians: dict[str, dict[str, float]] = {s: {} for s in subjects}
    for subj in subjects:
        g = sub[sub["subject_id"] == subj]
        alert_vals = g[g["state"] == ALERT]
        fatigue_vals = g[g["state"] == FATIGUE]
        for m in metrics:
            col = METRIC_COLUMNS[m]
            a_med = float(np.nanmedian(alert_vals[col])) if len(alert_vals) else float("nan")
            f_med = float(np.nanmedian(fatigue_vals[col])) if len(fatigue_vals) else float("nan")
            alert_medians[subj][m] = a_med
            fatigue_medians[subj][m] = f_med
            delta_medians[subj][m] = f_med - a_med if np.isfinite(f_med) and np.isfinite(a_med) else float("nan")

    results: list[DeltaChannelResult] = []
    for m in metrics:
        a_use = np.array([alert_medians[s][m] for s in subjects], dtype=np.float64)
        f_use = np.array([fatigue_medians[s][m] for s in subjects], dtype=np.float64)
        d_use = np.array([delta_medians[s][m] for s in subjects], dtype=np.float64)
        mask = np.isfinite(a_use) & np.isfinite(f_use) & np.isfinite(d_use)
        a_use, f_use, d_use = a_use[mask], f_use[mask], d_use[mask]
        n = mask.sum()
        if n < 3:
            continue

        # group-level paired test on subject-level state medians
        exp_dir = expected_directions.get(m, "none")
        diff = f_use - a_use
        try:
            _, p_two = sps.wilcoxon(f_use, a_use, zero_method="wilcox", alternative="two-sided")
        except ValueError:
            p_two = 1.0
        alt = {"increase": "greater", "decrease": "less"}.get(exp_dir, "two-sided")
        try:
            _, p_one = sps.wilcoxon(f_use, a_use, zero_method="wilcox", alternative=alt)
        except ValueError:
            p_one = 1.0
        sd = diff.std(ddof=1)
        dz_raw = float(diff.mean() / sd) if sd > 0 else float("nan")
        sign = {"increase": 1.0, "decrease": -1.0}.get(exp_dir, 0.0)
        dz_aligned = dz_raw * sign if sign else float("nan")
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            s = diff[idx].std(ddof=1)
            boots.append(diff[idx].mean() / s if s > 0 else np.nan)
        boots = np.asarray([b for b in boots if np.isfinite(b)])
        ci = (
            tuple(np.percentile(boots * sign, [2.5, 97.5])) if sign and boots.size else (float("nan"), float("nan"))
        )

        # single-sample Wilcoxon on per-subject Δ medians (vs 0)
        if exp_dir == "increase":
            ss_alt = "greater"
        elif exp_dir == "decrease":
            ss_alt = "less"
        else:
            ss_alt = "two-sided"
        try:
            _, p_ss = sps.wilcoxon(d_use, alternative=ss_alt)
        except ValueError:
            p_ss = 1.0
        d_group_median = float(np.median(d_use))
        d_group_ci = bootstrap_median_ci(d_use, n_boot=n_boot_subject, seed=seed + 1)

        n_consistent = int(np.sum(d_use > 0)) if exp_dir in ("increase", "none") else int(np.sum(d_use < 0))
        consistency = n_consistent / n

        res = DeltaChannelResult(
            metric=m,
            task_mode=task_mode,
            channel=channel,
            n_subjects=int(n),
            baseline_median_of_medians=float(np.median(a_use)),
            fatigue_median_of_medians=float(np.median(f_use)),
            p_wilcoxon_two_sided=float(p_two),
            p_wilcoxon_one_sided=float(p_one),
            dz_aligned=dz_aligned,
            dz_ci=(float(ci[0]), float(ci[1])) if np.isfinite(ci[0]) else (float("nan"), float("nan")),
            p_single_sample=float(p_ss),
            delta_median_of_medians=d_group_median,
            delta_group_ci=d_group_ci,
            n_consistent=n_consistent,
            consistency=consistency,
            n_direction_testable=int(n),
        )
        results.append(res)

    # per-subject summary table (forest-plot data)
    rows = []
    for subj in subjects:
        row = {"subject_id": subj, "task_mode": task_mode, "channel": channel}
        for m in metrics:
            row[f"baseline_{m}"] = alert_medians[subj][m]
            row[f"fatigue_median_{m}"] = fatigue_medians[subj][m]
            row[f"delta_median_{m}"] = delta_medians[subj][m]
        rows.append(row)
    summary_df = pd.DataFrame(rows)

    # per-subject bootstrap CIs for every metric (forest-plot data)
    ci_rows = []
    for subj in subjects:
        g = sub[sub["subject_id"] == subj]
        f_vals = g[g["state"] == FATIGUE]
        for m in metrics:
            col = METRIC_COLUMNS[m]
            b = baselines.get(subj, {}).get(m, float("nan"))
            vals = f_vals[col].to_numpy(dtype=np.float64) - b
            vals = vals[np.isfinite(vals)]
            lo, hi = bootstrap_median_ci(vals, n_boot=n_boot_subject, seed=seed + (hash(subj) + hash(m)) % 10_000)
            ci_rows.append(
                {
                    "subject_id": subj,
                    "task_mode": task_mode,
                    "channel": channel,
                    "metric": m,
                    "n_fatigue_windows": int(vals.size),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    ci_df = pd.DataFrame(ci_rows)
    merge_frames = []
    for m in metrics:
        part = ci_df[ci_df["metric"] == m][["subject_id", "ci_low", "ci_high"]].rename(
            columns={"ci_low": f"ci_low_{m}", "ci_high": f"ci_high_{m}"}
        )
        merge_frames.append(part)
    for part in merge_frames:
        summary_df = summary_df.merge(part, on="subject_id", how="left")
    return results, summary_df
