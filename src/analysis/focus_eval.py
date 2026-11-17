"""Evaluation-rigor primitives: pooled LOSO confusion matrix, subject-level
(cluster) bootstrap confidence intervals, and window-grid feature rebuild.

Added for the supervisor's "GAIPAT 协议核对 / 混淆矩阵 / 置信区间 / 窗长敏感性"
requirement (20261016). Orchestration lives in ``scripts/focus30_eval_metrics.py``.

Why a SUBJECT-level (cluster) bootstrap for the CI:
    windows are nested within subjects, so a window-level binomial/Wilson CI treats
    pseudo-replicates as independent and is far too narrow. Cross-subject inference
    is at the SUBJECT unit, so the CI resamples SUBJECTS (with replacement) and pools
    their held-out predictions — this is the cluster bootstrap, the correct interval
    for "accuracy on a new draw of subjects".

Label convention: y = 0 -> high-focus (alert), y = 1 -> low-focus (fatigue).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HIGH, LOW = 0, 1   # y encoding: 0 = high-focus/alert, 1 = low-focus/fatigue


def loso_predictions(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, seed: int = 42):
    """LOSO linear SVM (training-fold z-score); returns pooled (y_true, y_pred, subject).

    Mirrors the discriminability pipeline (focus30_feature_ablation.loso_linear_svm) but
    also returns the per-window predictions so a pooled confusion matrix and a
    subject-level bootstrap CI can be computed downstream.
    """
    from sklearn.svm import SVC

    X = np.asarray(X, float); y = np.asarray(y); subjects = np.asarray(subjects)
    yt, yp, ys = [], [], []
    for s in sorted(set(subjects.tolist())):
        te = subjects == s; tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit((Xtr - mu) / sd, y[tr])
        pred = clf.predict((Xte - mu) / sd)
        yt.extend(y[te].tolist()); yp.extend(pred.tolist()); ys.extend([s] * int(te.sum()))
    return np.asarray(yt), np.asarray(yp), np.asarray(ys)


def confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Pooled 2x2 confusion matrix (rows = true, cols = pred; classes [high, low]).

    Returns raw counts, row-normalised rates (per-true-class recall), precision,
    F1, overall accuracy and balanced accuracy.
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tn = int(((y_true == HIGH) & (y_pred == HIGH)).sum())   # true high, pred high
    fp = int(((y_true == HIGH) & (y_pred == LOW)).sum())    # true high, pred low
    fn = int(((y_true == LOW) & (y_pred == HIGH)).sum())    # true low,  pred high
    tp = int(((y_true == LOW) & (y_pred == LOW)).sum())     # true low,  pred low
    n = tn + fp + fn + tp
    recall_high = tn / (tn + fp) if (tn + fp) else float("nan")
    recall_low = tp / (tp + fn) if (tp + fn) else float("nan")
    prec_high = tn / (tn + fn) if (tn + fn) else float("nan")
    prec_low = tp / (tp + fp) if (tp + fp) else float("nan")
    f1_high = 2 * prec_high * recall_high / (prec_high + recall_high) if (prec_high + recall_high) else float("nan")
    f1_low = 2 * prec_low * recall_low / (prec_low + recall_low) if (prec_low + recall_low) else float("nan")
    return {
        "confusion_counts": {"true_high_pred_high": tn, "true_high_pred_low": fp,
                             "true_low_pred_high": fn, "true_low_pred_low": tp},
        "confusion_row_norm": {"true_high": [recall_high, 1 - recall_high],
                               "true_low": [1 - recall_low, recall_low]},
        "n_windows": n,
        "accuracy": (tn + tp) / n if n else float("nan"),
        "recall_high": recall_high, "recall_low": recall_low,
        "precision_high": prec_high, "precision_low": prec_low,
        "f1_high": f1_high, "f1_low": f1_low,
        "balanced_accuracy": float(np.nanmean([recall_high, recall_low])),
    }


def cluster_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray,
                         n_boot: int = 2000, seed: int = 42) -> dict:
    """Subject-level (cluster) bootstrap 95% CI for pooled LOSO accuracy.

    Resample SUBJECTS with replacement, pool their held-out window predictions,
    recompute accuracy; the 2.5/97.5 percentiles form the CI. This respects the
    subject clustering (windows are pseudo-replicates within a subject).
    """
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); subjects = np.asarray(subjects)
    uniq = np.array(sorted(set(subjects.tolist())))
    idx_by_subj = {s: np.where(subjects == s)[0] for s in uniq}
    rng = np.random.default_rng(seed)
    accs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_subj[s] for s in pick])
        accs[b] = float((y_pred[idx] == y_true[idx]).mean())
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return {"ci_low": float(lo), "ci_high": float(hi), "boot_mean": float(accs.mean()),
            "n_boot": n_boot, "unit": "subject (cluster bootstrap)"}


def rebuild_time_features(frame_store: dict, window: int, stride: int) -> pd.DataFrame:
    """Rebuild per-window TIME-domain features from raw drift at a given window grid.

    ``frame_store`` maps ``"{subj}_{task}_{state}"`` -> per-frame deviation (the keys of
    ``frame_deviations.npz``). Uses the frozen operator entry ``extract_operator``
    (deterministic, label-free) so every window grid shares one time-core estimator.
    Returns a long table with subject/task/state + sigma/iqr/theta/k per window.
    """
    from analysis import focus_operator as fo

    rows = []
    for key, drift in frame_store.items():
        parts = key.split("_")
        subj, task, state = parts[0], parts[1], parts[2]
        X = fo.extract_operator(np.asarray(drift, float), window=window, stride=stride, with_k=True)
        for r in X:
            rows.append({"subject_id": subj, "task_type": task, "state": state,
                         "sigma": r[0], "iqr": r[1], "theta": r[2], "k": r[3]})
    return pd.DataFrame(rows)


def eval_subset(feat: pd.DataFrame, cols: list[str], mode: str | None,
                n_boot: int, seed: int) -> dict:
    """Run LOSO on one feature subset -> confusion + subject-bootstrap CI.

    ``mode`` filters task_type (None/'all' = pool easy+hard). y = (state == fatigue).
    """
    from analysis import focus_operator as fo

    sub = feat if mode in (None, "all", "both") else feat[feat.task_type == mode]
    d = sub.dropna(subset=cols)
    if len(d) < 20 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
        return {}
    X = d[cols].to_numpy(float)
    y = (d["state"] == fo.FATIGUE).to_numpy(int)
    s = d["subject_id"].to_numpy()
    yt, yp, ys = loso_predictions(X, y, s, seed=seed)
    cm = confusion_metrics(yt, yp)
    ci = cluster_bootstrap_ci(yt, yp, ys, n_boot=n_boot, seed=seed)
    return {**cm, **ci, "n_subjects": int(len(set(ys.tolist())))}
