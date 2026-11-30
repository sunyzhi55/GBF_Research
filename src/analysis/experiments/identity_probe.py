"""P0 experiment: identity probe on the frozen operator features (n=19).

Question: how much IDENTITY information do (sigma, IQR, theta, k) carry?
This defends the cross-individual claim against the strongest alternative
explanation ("consistency is a projection of identity structure").

Why not literal LOSO: the held-out subject's ID class is absent from the
training fold, so a 19-class classifier can never predict it (acc == 0 by
construction; see legacy/scripts/linear_probe_identity.py). The probe question
is identity DECODABILITY, not identity generalisation to unseen people, so the
protocol is a WITHIN-SUBJECT split:

  * block_id = window_start // 256; blocks are shuffled within each
    (subject, state, task) stratum and dealt round-robin to 5 folds, 5 repeats;
  * PURGE: a window whose start is not a multiple of 256 spans two blocks;
    if those blocks land in different folds the window is dropped, so train
    and test frame ranges are strictly disjoint (W=256/S=128 windows overlap
    only with their immediate neighbour);
  * 19-class linear SVM (C=1, training-fold z-score) — same estimator as the
    state pipeline; primary statistic = subject-level macro ID-Acc (per-ID
    recall averaged equally) + macro bootstrap CI;
  * permutation null: WINDOW-level ID-label shuffle within (state, task) strata
    (a subject-level bijection is degenerate — ID-Acc is invariant under
    consistent class renaming), single fold repeat;
  * scopes: all / alert / sleepy (within-state identity decodability).

Input  : outputs/extraction/main/gamma_params_table.csv
         outputs/gate/state_manipulation/included_subjects.csv (n=19)
Outputs: per_subject.csv, folds.csv, summary.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import focus_eval as fe  # noqa: E402
from analysis.normalize import zscore  # noqa: E402
from analysis import paths as P  # noqa: E402

FEATURES = ["std_dev", "iqr", "theta_hat", "k_hat"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Identity probe (within-subject blocked 5-fold, 19-class linear SVM)")
    p.add_argument("--features", type=str,
                   default=str(P.extraction_path("main", "gamma_params_table.csv")))
    p.add_argument("--include-subjects", type=str,
                   default=f"{P.out('gate')}/included_subjects.csv")
    p.add_argument("--output-dir", type=str, default=P.out("boundary"))
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-reps", type=int, default=5)
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_windows(features_csv: str, include_csv: str | None) -> pd.DataFrame:
    d = pd.read_csv(features_csv, dtype={"subject_id": str})
    d["subject_id"] = d["subject_id"].str.zfill(2)
    d = d.dropna(subset=FEATURES).reset_index(drop=True)
    if include_csv:
        inc = pd.read_csv(include_csv, dtype={"id": str})
        if "condition" in inc.columns:
            inc = inc[inc["condition"] == "all"]
        keep = set(inc.loc[inc["included_in_main"].astype(str).str.lower() == "true", "id"].str.zfill(2))
        d = d[d["subject_id"].isin(keep)].reset_index(drop=True)
    return d


def assign_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42,
                 window: int = 256) -> pd.DataFrame:
    """Add block_id / fold / purged columns. Purged windows cross a fold boundary.

    Within each (subject, state, task) stratum the unique blocks are shuffled
    (rng = default_rng(seed)) and dealt round-robin to folds, so per-stratum
    block counts differ by at most 1 across folds. A window starting mid-block
    (window_start % window != 0) spans blocks b and b+1; it is purged when both
    blocks exist in the stratum and carry different folds. After purging, no
    training window shares a frame with any test window of the same fold
    WITHIN a sequence (different states/tasks are separate recordings).
    """
    d = df.reset_index(drop=True).copy()
    starts = d["window_start"].to_numpy(int)
    d["block_id"] = starts // window
    fold = np.full(len(d), -1, dtype=int)
    purged = np.zeros(len(d), dtype=bool)
    rng = np.random.default_rng(seed)
    for _, g in d.groupby(["subject_id", "task_type", "state"], sort=True):
        blocks = np.array(sorted(g["block_id"].unique()))
        perm = rng.permutation(blocks)
        bfold = {int(b): int(i % n_folds) for i, b in enumerate(perm)}
        for pos in g.index.to_numpy():
            b = int(d.at[pos, "block_id"])
            f = bfold[b]
            if starts[pos] % window != 0:
                fn = bfold.get(b + 1)
                if fn is not None and fn != f:
                    purged[pos] = True
                    continue
            fold[pos] = f
    d["fold"] = fold
    d["purged"] = purged
    return d


def kfold_id_predictions(X: np.ndarray, y: np.ndarray, folds: np.ndarray,
                         seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """k-fold linear SVM with training-fold z-score (mirrors fe.loso_predictions).

    y holds subject IDs; returned (y_true, y_pred) are pooled held-out predictions.
    """
    from sklearn.svm import SVC

    X = np.asarray(X, float); y = np.asarray(y); folds = np.asarray(folds)
    yt, yp = [], []
    for f in sorted(set(folds.tolist())):
        te = folds == f; tr = ~te
        if te.sum() == 0 or tr.sum() == 0 or len(set(y[tr].tolist())) < 2:
            continue
        clf = SVC(kernel="linear", C=1.0, random_state=seed).fit(zscore(X[tr]), y[tr])
        pred = clf.predict(zscore(X[te], ref=X[tr]))
        yt.extend(y[te].tolist()); yp.extend(pred.tolist())
    return np.asarray(yt), np.asarray(yp)


def _per_subject_acc(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    sm = fe.subject_level_metrics(yt, yp, yt)
    return {s: v["accuracy"] for s, v in sm["per_subject"].items()}


def run_probe(d: pd.DataFrame, n_folds: int, n_reps: int, seed: int,
              window: int = 256) -> dict:
    """Repeated blocked k-fold probe; point estimate = mean over repeats."""
    subjects = sorted(d["subject_id"].unique().tolist())
    acc_mat = np.full((n_reps, len(subjects)), np.nan)
    fold_rows = []
    n_purged = []
    for rep in range(n_reps):
        a = assign_folds(d, n_folds=n_folds, seed=seed + rep, window=window)
        n_purged.append(int(a["purged"].sum()))
        keep = a[~a["purged"]]
        X = keep[FEATURES].to_numpy(float)
        y = keep["subject_id"].to_numpy()
        yt, yp = kfold_id_predictions(X, y, keep["fold"].to_numpy(), seed=seed)
        accs = _per_subject_acc(yt, yp)
        for j, s in enumerate(subjects):
            acc_mat[rep, j] = accs.get(s, np.nan)
        pred_map = {}
        off = 0
        for f in sorted(set(keep["fold"].tolist())):
            m = (keep["fold"] == f).to_numpy()
            n = int(m.sum())
            pred_map[f] = (yt[off:off + n], yp[off:off + n])
            off += n
        # rebuild per-window predictions in keep order
        preds = np.empty(len(keep), dtype=object)
        for f in sorted(set(keep["fold"].tolist())):
            m = (keep["fold"] == f).to_numpy()
            preds[m] = pred_map[f][1]
        for pos, (_, r) in enumerate(keep.iterrows()):
            fold_rows.append({"subject_id": r["subject_id"], "task_type": r["task_type"],
                              "state": r["state"], "window_start": int(r["window_start"]),
                              "block_id": int(r["block_id"]), "rep": rep,
                              "fold": int(r["fold"]), "y_true": r["subject_id"],
                              "y_pred": preds[pos]})
    per_subject_mean = np.nanmean(acc_mat, axis=0)
    macro_per_rep = np.nanmean(acc_mat, axis=1)
    return {
        "subjects": subjects,
        "per_subject_mean": per_subject_mean,
        "per_subject_std_reps": np.nanstd(acc_mat, axis=0, ddof=1) if n_reps > 1 else np.zeros(len(subjects)),
        "macro_per_rep": macro_per_rep,
        "macro_id_acc": float(np.nanmean(per_subject_mean)),
        "n_purged_per_rep": n_purged,
        "fold_rows": fold_rows,
        "n_windows": int(len(d)),
    }


def permutation_null(d: pd.DataFrame, n_perm: int, n_folds: int, seed: int,
                     window: int = 256) -> dict:
    """Null distribution of macro ID-Acc under WINDOW-level ID-label shuffling.

    A subject-level bijection would be degenerate: macro ID-Acc is invariant
    under a consistent class renaming (feature clusters still map 1:1 to the
    renamed labels). The null must break the window->ID association: shuffle
    ID labels across windows within (state, task) strata (preserving label
    counts per stratum), reusing one fold assignment (seed).
    """
    a = assign_folds(d, n_folds=n_folds, seed=seed, window=window)
    keep = a[~a["purged"]].reset_index(drop=True)
    X = keep[FEATURES].to_numpy(float)
    y = keep["subject_id"].to_numpy()
    folds = keep["fold"].to_numpy()
    strata = [idx.to_numpy() for _, idx in keep.groupby(["state", "task_type"]).groups.items()]
    rng = np.random.default_rng(seed + 10000)
    null = np.empty(n_perm)
    for p in range(n_perm):
        y_perm = y.copy()
        for pos in strata:
            y_perm[pos] = rng.permutation(y[pos])
        yt, yp = kfold_id_predictions(X, y_perm, folds, seed=seed)
        null[p] = float(np.mean(list(_per_subject_acc(yt, yp).values())))
    return {"null": null, "null_mean": float(null.mean()), "n_perm": n_perm}


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    args = parse_args()
    d = load_windows(args.features, args.include_subjects)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    n_subjects = d["subject_id"].nunique()
    chance = 1.0 / n_subjects
    states = sorted(d["state"].unique().tolist())
    scopes = {"all": d}
    for s in states:
        scopes[s] = d[d["state"] == s].reset_index(drop=True)

    per_subject_rows, fold_rows, per_scope = [], [], {}
    for name, sub in scopes.items():
        res = run_probe(sub, args.n_folds, args.n_reps, args.seed, args.window)
        ci = fe.macro_bootstrap_ci(res["per_subject_mean"], n_boot=args.n_boot, seed=args.seed)
        pn = permutation_null(sub, args.n_perm, args.n_folds, args.seed, args.window)
        obs = res["macro_id_acc"]
        perm_p = float((1 + int((pn["null"] >= obs).sum())) / (1 + pn["n_perm"]))
        per_scope[name] = {
            "macro_id_acc": obs,
            "macro_ci_low": ci["ci_low"], "macro_ci_high": ci["ci_high"],
            "macro_per_rep": [float(v) for v in res["macro_per_rep"]],
            "chance": chance, "perm_p": perm_p, "perm_null_mean": pn["null_mean"],
            "n_perm": pn["n_perm"], "n_subjects": int(len(res["subjects"])),
            "n_windows": res["n_windows"], "n_purged_per_rep": res["n_purged_per_rep"],
        }
        for j, s in enumerate(res["subjects"]):
            per_subject_rows.append({"subject_id": s, "scope": name,
                                     "id_acc_mean": float(res["per_subject_mean"][j]),
                                     "id_acc_std_reps": float(res["per_subject_std_reps"][j]),
                                     "n_windows": int((sub["subject_id"] == s).sum())})
        for r in res["fold_rows"]:
            r["scope"] = name
            fold_rows.append(r)
        print(f"[{name}] macro ID-Acc = {obs:.3f} CI [{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] "
              f"chance = {chance:.3f} perm p = {perm_p:.4f}")

    pd.DataFrame(per_subject_rows).to_csv(out / "identity_probe_per_subject.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "identity_probe_folds.csv", index=False)
    summary = {
        "experiment": "identity_probe",
        "protocol": "within-subject blocked k-fold (purged), repeated; 19-class linear SVM C=1, training-fold z-score",
        "features": FEATURES,
        "n_folds": args.n_folds, "n_reps": args.n_reps, "seed": args.seed,
        "window": args.window, "n_subjects": int(n_subjects), "chance": chance,
        "per_scope": per_scope,
        "state_loso_reference": 0.837,
        "within_subject_state_dz_reference": 3.006,
        "interpretation": "ID-Acc >> chance quantifies identity information in the features; "
                          "the cross-individual STATE claim rests on within-subject repeatability "
                          "(d_z=3.006, 19/19) and LOSO state transfer, not on identity decoupling.",
        "loso_infeasibility_note": "literal LOSO ID prediction is structurally 0 (held-out class unseen); "
                                   "see legacy/scripts/linear_probe_identity.py",
    }
    (out / "identity_probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                      encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
