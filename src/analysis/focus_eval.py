"""Evaluation-rigor primitives: pooled LOSO confusion matrix, subject-level
(cluster) bootstrap confidence intervals, and window-grid feature rebuild.

Added for the supervisor's "GAIPAT 协议核对 / 混淆矩阵 / 置信区间 / 窗长敏感性"
requirement (20261016). Orchestration lives in ``scripts/focus30_eval_metrics.py``.

Statistical unit (supervisor 20261120): the PRIMARY LOSO statistic is the
SUBJECT-level macro average — each held-out subject's accuracy counts equally,
regardless of window count ("average performance on a new subject"). The pooled
window-level accuracy is SECONDARY: overlapping windows make window-rich
subjects dominate it. The macro statistic is paired with a macro bootstrap CI
(resample subject accuracies uniformly); the pooled cluster bootstrap CI is kept
as the secondary interval for the pooled point estimate.

Why a SUBJECT-level (cluster) bootstrap for the CI:
    windows are nested within subjects, so a window-level binomial/Wilson CI treats
    pseudo-replicates as independent and is far too narrow. Cross-subject inference
    is at the SUBJECT unit, so the CI resamples SUBJECTS (with replacement) — this
    is the cluster bootstrap, the correct interval for "accuracy on a new draw of
    subjects".

Label convention: y = 0 -> high-focus (alert), y = 1 -> low-focus (fatigue).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HIGH, LOW = 0, 1   # y encoding: 0 = high-focus/alert, 1 = low-focus/fatigue


def loso_predictions(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, seed: int = 42,
                     with_scores: bool = False):
    """LOSO linear SVM (training-fold z-score); returns pooled (y_true, y_pred, subject).

    Mirrors the discriminability pipeline (focus30_feature_ablation.loso_linear_svm) but
    also returns the per-window predictions so a pooled confusion matrix and a
    subject-level bootstrap CI can be computed downstream. With ``with_scores=True``
    a 4th array is returned: the SVM decision-function score per held-out window
    (positive -> class 1 / low-focus), enabling per-subject and pooled AUC.
    """
    from sklearn.svm import SVC

    X = np.asarray(X, float); y = np.asarray(y); subjects = np.asarray(subjects)
    yt, yp, ys, sc = [], [], [], []
    for s in sorted(set(subjects.tolist())):
        te = subjects == s; tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit((Xtr - mu) / sd, y[tr])
        Xte_z = (Xte - mu) / sd
        pred = clf.predict(Xte_z)
        yt.extend(y[te].tolist()); yp.extend(pred.tolist()); ys.extend([s] * int(te.sum()))
        if with_scores:
            sc.extend(clf.decision_function(Xte_z).tolist())
    if with_scores:
        return np.asarray(yt), np.asarray(yp), np.asarray(ys), np.asarray(sc)
    return np.asarray(yt), np.asarray(yp), np.asarray(ys)


def loso_fold_stats(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, seed: int = 42,
                    state_split: bool = False) -> dict:
    """LOSO linear SVM -> per-fold table statistics (the single implementation).

    This is the classifier that produced the paper's discriminability numbers, and
    it used to exist as three near-identical copies (FatigueGuard ablation, GAIPAT
    cross-dataset, gaze-dynamics increment). Keeping one copy removes the drift
    risk while the returned per-subject records keep each caller's schema:

    Parameters
    ----------
    state_split : bool
        When True the per-subject records carry ``acc_high`` / ``acc_low`` (the
        FatigueGuard ablation and boundary tables report them); the GAIPAT table
        passes False and therefore has exactly the old column set.

    Returns
    -------
    dict with ``accuracy`` (pooled), ``n_windows``, ``n_folds``,
    ``fold_acc_mean`` / ``fold_acc_median`` / ``fold_acc_std`` (subject-level
    macro view), ``subject_macro_auc``, ``n_auc_subjects``, ``pooled_auc`` and
    ``per_subject`` (accuracy / n_windows [/ acc_high / acc_low] / auc).
    """
    from sklearn.svm import SVC

    subjects = np.asarray(subjects)
    uniq = sorted(set(subjects.tolist()))
    per_subject: dict[str, dict] = {}
    yt_all, yp_all, subj_all, sc_all = [], [], [], []
    for s in uniq:
        te = subjects == s
        tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr])) < 2:
            continue
        Xtr, Xte = X[tr], X[te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        clf = SVC(kernel="linear", C=1.0, random_state=seed)
        clf.fit((Xtr - mu) / sd, y[tr])
        Xte_z = (Xte - mu) / sd
        pred = clf.predict(Xte_z)
        acc = float((pred == y[te]).mean())
        # per-state correctness (balanced view; classes may be imbalanced per subject)
        hi = y[te] == 0
        lo = y[te] == 1
        record = {"accuracy": acc, "n_windows": int(te.sum())}
        if state_split:
            record["acc_high"] = float((pred[hi] == 0).mean()) if hi.any() else float("nan")
            record["acc_low"] = float((pred[lo] == 1).mean()) if lo.any() else float("nan")
        per_subject[str(s)] = record
        yt_all.extend(y[te].tolist()); yp_all.extend(pred.tolist()); subj_all.extend([s] * int(te.sum()))
        sc_all.extend(clf.decision_function(Xte_z).tolist())
    yt, yp = np.asarray(yt_all), np.asarray(yp_all)
    sm = subject_level_metrics(yt, yp, np.asarray(subj_all), scores=np.asarray(sc_all))
    for sj, v in sm["per_subject"].items():
        per_subject[sj]["auc"] = v["auc"]
    accs = [v["accuracy"] for v in per_subject.values()]
    return {
        "accuracy": float((yt == yp).mean()) if yt.size else float("nan"),
        "n_windows": int(yt.size), "n_folds": len(per_subject),
        "fold_acc_mean": float(np.mean(accs)) if accs else float("nan"),
        "fold_acc_median": float(np.median(accs)) if accs else float("nan"),
        "fold_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"),
        "subject_macro_auc": sm["subject_macro_auc"],
        "n_auc_subjects": sm["n_auc_subjects"],
        "pooled_auc": sm["pooled_auc"],
        "per_subject": per_subject,
    }


def loso_pooled_accuracy(X: np.ndarray, y: np.ndarray, subjects: np.ndarray,
                         seed: int = 42) -> float:
    """Pooled window-level LOSO accuracy only (gaze-dynamics increment check)."""
    yt, yp, _ys = loso_predictions(X, y, subjects, seed=seed)
    return float((yt == yp).mean()) if yt.size else float("nan")


def subject_level_metrics(y_true: np.ndarray, y_pred: np.ndarray, subjects: np.ndarray,
                          scores: np.ndarray | None = None) -> dict:
    """PRIMARY unit: per-subject LOSO accuracy/AUC, macro-averaged over subjects.

    Each held-out subject contributes equally (macro mean / median), so window-rich
    subjects do not dominate. Per-subject AUC needs decision scores AND both classes
    within the subject; single-class subjects get NaN AUC and are excluded from the
    macro AUC (their accuracy still counts). Pooled AUC is reported as secondary.
    """
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); subjects = np.asarray(subjects)
    if scores is not None:
        scores = np.asarray(scores, float)
    per_subject = {}
    for s in sorted(set(subjects.tolist())):
        m = subjects == s
        acc = float((y_pred[m] == y_true[m]).mean())
        auc = float("nan")
        if scores is not None and len(set(y_true[m].tolist())) == 2:
            auc = float(roc_auc_score(y_true[m], scores[m]))
        per_subject[str(s)] = {"accuracy": acc, "auc": auc, "n_windows": int(m.sum())}
    accs = np.array([v["accuracy"] for v in per_subject.values()])
    aucs = np.array([v["auc"] for v in per_subject.values()])
    finite_auc = aucs[np.isfinite(aucs)]
    pooled_auc = float("nan")
    if scores is not None and len(set(y_true.tolist())) == 2:
        pooled_auc = float(roc_auc_score(y_true, scores))
    return {
        "subject_macro_accuracy": float(accs.mean()) if accs.size else float("nan"),
        "subject_median_accuracy": float(np.median(accs)) if accs.size else float("nan"),
        "subject_acc_std": float(accs.std(ddof=1)) if accs.size > 1 else float("nan"),
        "subject_macro_auc": float(finite_auc.mean()) if finite_auc.size else float("nan"),
        "n_auc_subjects": int(finite_auc.size),
        "pooled_auc": pooled_auc,
        "n_subjects": int(accs.size),
        "per_subject": per_subject,
    }


def macro_bootstrap_ci(subject_accs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """95% CI for the SUBJECT-level macro accuracy (primary statistic).

    Resample the per-subject accuracies uniformly with replacement (each subject
    counts once, regardless of window count) and take the 2.5/97.5 percentiles of
    the bootstrap means. This is the interval paired with the macro point estimate;
    ``cluster_bootstrap_ci`` remains the secondary interval for the pooled estimate.
    """
    accs = np.asarray(subject_accs, float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = float(rng.choice(accs, size=accs.size, replace=True).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"ci_low": float(lo), "ci_high": float(hi), "boot_mean": float(boots.mean()),
            "n_boot": n_boot, "unit": "subject (macro bootstrap)"}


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
    """Run LOSO on one feature subset -> subject-level (primary) + pooled (secondary).

    ``mode`` filters task_type (None/'all' = pool easy+hard). y = (state == fatigue).
    Primary: subject macro/median accuracy + macro bootstrap CI + macro AUC.
    Secondary: pooled confusion matrix, pooled accuracy + cluster bootstrap CI, pooled AUC.
    """
    from analysis import focus_operator as fo

    sub = feat if mode in (None, "all", "both") else feat[feat.task_type == mode]
    d = sub.dropna(subset=cols)
    if len(d) < 20 or d["state"].nunique() < 2 or d["subject_id"].nunique() < 3:
        return {}
    X = d[cols].to_numpy(float)
    y = (d["state"] == fo.FATIGUE).to_numpy(int)
    s = d["subject_id"].to_numpy()
    yt, yp, ys, scores = loso_predictions(X, y, s, seed=seed, with_scores=True)
    cm = confusion_metrics(yt, yp)
    ci = cluster_bootstrap_ci(yt, yp, ys, n_boot=n_boot, seed=seed)
    sm = subject_level_metrics(yt, yp, ys, scores=scores)
    macro_ci = macro_bootstrap_ci(
        np.array([v["accuracy"] for v in sm["per_subject"].values()]), n_boot=n_boot, seed=seed)
    return {**cm, **ci,
            "subject_macro_accuracy": sm["subject_macro_accuracy"],
            "subject_median_accuracy": sm["subject_median_accuracy"],
            "subject_acc_std": sm["subject_acc_std"],
            "subject_macro_auc": sm["subject_macro_auc"],
            "n_auc_subjects": sm["n_auc_subjects"],
            "pooled_auc": sm["pooled_auc"],
            "macro_ci_low": macro_ci["ci_low"], "macro_ci_high": macro_ci["ci_high"],
            "n_subjects": int(len(set(ys.tolist())))}
