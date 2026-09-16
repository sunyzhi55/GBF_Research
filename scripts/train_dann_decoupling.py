#!/usr/bin/env python
"""Experiment 4 — DANN adversarial identity-decoupling verification (plan v3).

Hypothesis H3: the raw window-level distribution features
[θ̂, σ, IQR, k̂] carry residual identity information (individual gaze
habits + L2CS-Net estimation biases); a domain-adversarial network with a
gradient-reversal layer can suppress that identity information to near
random (20-class chance = 5%) WITHOUT damaging state discriminability.

Conditions
----------
  A (no adversarial) : feature encoder F + state classifier C_S only.
  B (adversarial)    : F + C_S + identity head C_D behind a GRL.
  C (Δ upper bound)  : F + C_S on baseline-subtracted Δ features
                       [Δθ, Δσ, ΔIQR, Δk] (no adversarial).

Metrics (plan v3 §4.8)
----------------------
  ID-Acc    : 20-class identity accuracy on the held-out validation
              windows via a linear probe fitted on the encoder features
              (random baseline = 5%).  Expected: A ~60–70% → B ~5–10%.
  State-Acc : alert/fatigue accuracy on the validation windows.
              Expected: B ≥ 85% and B ≈ C (adversarial replaces Δ).
  LOSO State-Acc (supplementary): cross-individual generalization of the
              state classifier, 19 subjects train → 1 test.

Usage
-----
  python scripts/train_dann_decoupling.py \
      --results-dir outputs/core_experiment/extraction \
      --output-dir outputs/core_experiment/dann
  python scripts/train_dann_decoupling.py ... --smoke-subjects 4 --epochs 10   # smoke test
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from analysis.delta_framework import delta_windows  # noqa: E402
from analysis.nature_style import set_nature_rc  # noqa: E402

FEATURE_COLUMNS = ["theta_hat", "std_dev", "iqr", "k_hat"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 4: DANN identity-decoupling verification")
    p.add_argument("--results-dir", type=str, default="outputs/core_experiment/extraction")
    p.add_argument("--output-dir", type=str, default="outputs/core_experiment/dann")
    p.add_argument("--task-mode", type=str, default="all", help="all | easy | hard")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--feat-dim", type=int, default=32)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-lambda", type=float, default=1.0, help="final GRL strength for condition B")
    p.add_argument("--warmup-frac", type=float, default=0.2, help="fraction of epochs with lambda=0")
    p.add_argument("--val-frac", type=float, default=0.2, help="subject×state-stratified validation fraction")
    p.add_argument("--probe-c", type=float, default=1.0, help="L2 regularisation of the linear identity probe")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0", help="cuda | cpu (default: auto)")
    p.add_argument("--smoke-subjects", type=int, default=0, help="Use only the first N subjects (smoke test)")
    p.add_argument("--skip-loso", action="store_true", help="Skip the LOSO State-Acc loop (faster)")
    p.add_argument("--skip-tsne", action="store_true")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────────────────


def load_features(df: pd.DataFrame, task_mode: str, condition: str, subject_filter=None):
    """Return (X [n,4], state labels [n], identity labels [n], subject ids).

    condition 'raw' uses the raw features; condition 'delta' uses the
    subject-baseline-subtracted Δ features (delta_framework).
    """
    sub = df
    if task_mode not in ("all", "both", "all_tasks"):
        sub = sub[sub["task_type"] == task_mode]
    sub = sub.dropna(subset=FEATURE_COLUMNS)
    if subject_filter is not None:
        sub = sub[sub["subject_id"].isin(subject_filter)]

    if condition == "delta":
        pack = delta_windows(df, task_mode, ("theta", "sigma", "iqr", "k"), "task_type")
        if pack is None:
            raise SystemExit("delta features unavailable (need alert windows for every subject)")
        X, y_state, subjects, _ = pack
        if subject_filter is not None:
            keep = np.isin(subjects, subject_filter)
            X, y_state, subjects = X[keep], y_state[keep], subjects[keep]
        return X, y_state, subjects

    X = sub[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_state = (sub["state"] == "fatigue").to_numpy(dtype=np.int64)
    subjects = sub["subject_id"].to_numpy()
    return X, y_state, subjects


def stratified_split(subjects: np.ndarray, states: np.ndarray, val_frac: float, seed: int):
    """Subject×state-stratified window split: every subject and state keeps
    windows in BOTH train and validation (required for the 20-class ID probe)."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for subj in np.unique(subjects):
        for state in (0, 1):
            idx = np.where((subjects == subj) & (states == state))[0]
            if idx.size == 0:
                continue
            rng.shuffle(idx)
            n_val = max(1, int(round(idx.size * val_frac)))
            val_idx.extend(idx[:n_val].tolist())
            train_idx.extend(idx[n_val:].tolist())
    return np.asarray(train_idx), np.asarray(val_idx)


# ──────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────


def build_model(n_features: int, hidden: int, feat_dim: int, n_subjects: int, adversarial: bool, device):
    import torch
    from torch import nn

    from models.grl import GradientReverseLayer

    encoder = nn.Sequential(
        nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, feat_dim),
    )
    state_head = nn.Linear(feat_dim, 2)
    id_head = nn.Linear(feat_dim, n_subjects) if adversarial else None
    grl = GradientReverseLayer() if adversarial else None
    return {
        "encoder": encoder.to(device),
        "state_head": state_head.to(device),
        "id_head": id_head.to(device) if id_head is not None else None,
        "grl": grl,
    }


def encode(model, X_t):
    return model["encoder"](X_t)


def train_encoder(model, X_tr, y_state_tr, y_id_tr, epochs, batch_size, lr, max_lambda, warmup_frac, seed):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    device = next(model["encoder"].parameters()).device
    opt = torch.optim.AdamW(
        [p for head in ("encoder", "state_head", "id_head") if model[head] is not None
         for p in model[head].parameters()],
        lr=lr, weight_decay=1e-4,
    )
    ce = nn.CrossEntropyLoss()
    n = X_tr.shape[0]
    warmup_epochs = int(epochs * warmup_frac)
    X_t = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    ys_t = torch.as_tensor(y_state_tr, dtype=torch.long, device=device)
    yi_t = torch.as_tensor(y_id_tr, dtype=torch.long, device=device)
    for epoch in range(epochs):
        lam = 0.0 if epoch < warmup_epochs else max_lambda * (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            z = encode(model, X_t[idx])
            loss = ce(model["state_head"](z), ys_t[idx])
            if model["id_head"] is not None and lam > 0:
                z_rev = model["grl"](z, lam)
                loss = loss + ce(model["id_head"](z_rev), yi_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def predict_state(model, X):
    import torch

    device = next(model["encoder"].parameters()).device
    model["encoder"].eval()
    model["state_head"].eval()
    with torch.no_grad():
        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        logits = []
        for start in range(0, X_t.shape[0], 4096):
            logits.append(model["state_head"](encode(model, X_t[start : start + 4096])).cpu())
        return torch.cat(logits).argmax(dim=1).numpy()


def encode_numpy(model, X, batch: int = 4096) -> np.ndarray:
    import torch

    device = next(model["encoder"].parameters()).device
    model["encoder"].eval()
    outs = []
    with torch.no_grad():
        X_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        for start in range(0, X_t.shape[0], batch):
            outs.append(encode(model, X_t[start : start + batch]).cpu().numpy())
    return np.concatenate(outs)


# ──────────────────────────────────────────────────────────────────────
# Main experiment
# ──────────────────────────────────────────────────────────────────────


def run_condition(condition: str, args, subject_to_id: dict, device) -> tuple[dict, dict, tuple]:
    """Train one condition and evaluate ID-Acc (probe) + State-Acc."""
    from sklearn.linear_model import LogisticRegression

    condition_features = "delta" if condition == "C" else "raw"
    X, y_state_arr, subj_arr = load_features(_GLOBAL_DF, args.task_mode, condition_features)
    n_subjects = len(np.unique(subj_arr))
    tr_idx, va_idx = stratified_split(subj_arr, y_state_arr, args.val_frac, args.seed)

    mu, sd = X[tr_idx].mean(axis=0), X[tr_idx].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    X_z = (X - mu) / sd

    adversarial = condition == "B"
    model = build_model(X_z.shape[1], args.hidden_dim, args.feat_dim, n_subjects, adversarial, device)
    y_id = np.array([subject_to_id[s] for s in subj_arr])
    train_encoder(
        model, X_z[tr_idx], y_state_arr[tr_idx], y_id[tr_idx],
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        max_lambda=args.max_lambda, warmup_frac=args.warmup_frac, seed=args.seed,
    )

    # State-Acc on the validation windows
    state_pred = predict_state(model, X_z[va_idx])
    state_acc = float((state_pred == y_state_arr[va_idx]).mean())

    # ID-Acc: linear probe on the (frozen) encoder features, train → val
    feats_tr = encode_numpy(model, X_z[tr_idx])
    feats_va = encode_numpy(model, X_z[va_idx])
    probe = LogisticRegression(max_iter=2000, C=args.probe_c)
    probe.fit(feats_tr, y_id[tr_idx])
    id_acc = float(probe.score(feats_va, y_id[va_idx]))

    result = {
        "condition": condition,
        "adversarial": adversarial,
        "feature_kind": condition_features,
        "id_acc": id_acc,
        "state_acc": state_acc,
        "n_train_windows": int(tr_idx.size),
        "n_val_windows": int(va_idx.size),
        "n_subjects": n_subjects,
    }
    return result, model, (X_z, y_state_arr, subj_arr, tr_idx, va_idx)


def loso_state_accuracy(condition: str, args, device) -> dict:
    """Cross-individual generalization: 19 subjects train → 1 subject test."""
    condition_features = "delta" if condition == "C" else "raw"
    X, y_state, subjects = load_features(_GLOBAL_DF, args.task_mode, condition_features)
    subjects_unique = sorted(set(subjects.tolist()))
    accs = []
    for subj in subjects_unique:
        test_mask = subjects == subj
        train_mask = ~test_mask
        mu, sd = X[train_mask].mean(axis=0), X[train_mask].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xz = (X - mu) / sd
        n_subjects = len(subjects_unique)
        model = build_model(Xz.shape[1], args.hidden_dim, args.feat_dim, n_subjects, False, device)
        y_id_all = np.zeros(len(subjects), dtype=np.int64)  # unused without adversarial
        train_encoder(
            model, Xz[train_mask], y_state[train_mask], y_id_all[train_mask],
            epochs=args.loso_epochs, batch_size=args.batch_size, lr=args.lr,
            max_lambda=0.0, warmup_frac=0.0, seed=args.seed,
        )
        pred = predict_state(model, Xz[test_mask])
        accs.append(float((pred == y_state[test_mask]).mean()))
    return {"condition": condition, "loso_state_acc_mean": float(np.mean(accs)),
            "loso_state_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"),
            "n_folds": len(accs)}


def make_figures(results: list[dict], tsne_data: dict, args, out_dir: Path):
    import matplotlib.pyplot as plt

    set_nature_rc()
    df = pd.DataFrame(results)

    # ---- Figure 4a: ID-Acc bars (A / B / C) + random baseline 5% ----
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    order = [r for r in ("A", "B", "C") if r in set(df["condition"])]
    vals = [float(df[df.condition == c]["id_acc"].iloc[0]) for c in order]
    colors = {"A": "#7A7A7A", "B": "#2E86AB", "C": "#A23B72"}
    ax.bar(range(len(order)), vals, width=0.55, color=[colors[c] for c in order], alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax.axhline(0.05, color="0.4", linestyle="--", linewidth=0.8)
    ax.text(len(order) - 0.45, 0.062, "random = 5%", fontsize=6, ha="right", color="0.3")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"Condition {c}" for c in order], fontsize=6.5)
    ax.set_ylabel("Identity accuracy (20-class)")
    ax.set_ylim(0, 1.0)
    ax.set_title("(a) ID-Acc: adversarial suppression", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4a_dann_idacc.png", dpi=300)
    fig.savefig(out_dir / "fig4a_dann_idacc.pdf")
    plt.close(fig)

    # ---- Figure 4b: State-Acc bars (A / B / C) ----
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    vals = [float(df[df.condition == c]["state_acc"].iloc[0]) for c in order]
    ax.bar(range(len(order)), vals, width=0.55, color=[colors[c] for c in order], alpha=0.9)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"Condition {c}" for c in order], fontsize=6.5)
    ax.set_ylabel("State accuracy (Alert/Fatigue)")
    ax.set_ylim(0, 1.08)
    ax.set_title("(b) State-Acc: preserved under adversarial", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4b_dann_stateacc.png", dpi=300)
    fig.savefig(out_dir / "fig4b_dann_stateacc.pdf")
    plt.close(fig)

    # ---- t-SNE 2×2: identity vs state colouring, conditions A vs B ----
    if tsne_data and not args.skip_tsne:
        from sklearn.manifold import TSNE

        fig, axes = plt.subplots(2, 2, figsize=(7.08, 6.6))
        for row, cond in enumerate(("A", "B")):
            if cond not in tsne_data:
                continue
            feats, y_state, y_id = tsne_data[cond]
            emb = TSNE(n_components=2, random_state=args.seed, init="pca",
                       perplexity=min(30, max(5, len(feats) // 100))).fit_transform(feats)
            axes[row][0].scatter(emb[:, 0], emb[:, 1], c=y_id, cmap="tab20", s=3, alpha=0.7)
            axes[row][0].set_title(f"Condition {cond} — identity colour", fontsize=7)
            axes[row][1].scatter(emb[:, 0], emb[:, 1], c=y_state, cmap="coolwarm", s=3, alpha=0.7)
            axes[row][1].set_title(f"Condition {cond} — state colour", fontsize=7)
            for ax_ in (axes[row][0], axes[row][1]):
                ax_.set_xticks([])
                ax_.set_yticks([])
        fig.suptitle("Encoder features: identity entangled (A) vs decoupled (B)", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4c_dann_tsne.png", dpi=300)
        fig.savefig(out_dir / "fig4c_dann_tsne.pdf")
        plt.close(fig)


def main() -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    args = parse_args()
    set_nature_rc()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    results_dir = Path(args.results_dir)
    table_path = results_dir / "gamma_params_table.csv"
    if not table_path.exists():
        raise SystemExit(f"missing {table_path}; run the extraction first")
    df = pd.read_csv(table_path, dtype={"subject_id": str})
    if "iqr" not in df.columns:
        raise SystemExit("gamma_params_table.csv lacks 'iqr' — re-run extraction (plan v3)")
    if args.smoke_subjects > 0:
        keep = sorted(df["subject_id"].unique())[: args.smoke_subjects]
        df = df[df["subject_id"].isin(keep)]
        print(f"[smoke] using {len(keep)} subjects")
    globals()["_GLOBAL_DF"] = df

    subjects = sorted(df["subject_id"].unique())
    subject_to_id = {s: i for i, s in enumerate(subjects)}
    print(f"Subjects: {len(subjects)} | task_mode: {args.task_mode} | device: {device}")
    print(f"Epochs: {args.epochs} | max GRL λ: {args.max_lambda} (warmup {args.warmup_frac:.0%})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    tsne_data: dict = {}
    models: dict[str, dict] = {}
    bundles: dict[str, tuple] = {}
    for condition in ("A", "B", "C"):
        res, model, bundle = run_condition(condition, args, subject_to_id, device)
        results.append(res)
        models[condition] = model
        bundles[condition] = bundle
        print(f"  Condition {condition} ({res['feature_kind']} features, adversarial={res['adversarial']}): "
              f"ID-Acc = {res['id_acc']*100:.1f}% | State-Acc = {res['state_acc']*100:.1f}%")

    if not args.skip_loso:
        args.loso_epochs = max(20, args.epochs // 2)
        for condition in ("A", "B", "C"):
            r = loso_state_accuracy(condition, args, device)
            results.append(r)
            print(f"  Condition {condition} LOSO State-Acc = {r['loso_state_acc_mean']*100:.1f}% "
                  f"(±{r['loso_state_acc_std']*100:.1f}%)")

    if not args.skip_tsne:
        for condition in ("A", "B"):
            X_z, y_state, subj_arr, _, _ = bundles[condition]
            feats = encode_numpy(models[condition], X_z)
            y_id = np.array([subject_to_id[s] for s in subj_arr])
            tsne_data[condition] = (feats, y_state, y_id)
    make_figures(results, tsne_data, args, out_dir)

    pd.DataFrame(results).to_csv(out_dir / "dann_results.csv", index=False, float_format="%.6g")
    (out_dir / "dann_config.json").write_text(
        json.dumps({k: v for k, v in vars(args).items()}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nOutputs written to: {out_dir.resolve()}")
    print("Expected pattern (plan v3 §4.8): ID-Acc A ~60–70% → B ~5–10% (random=5%); State-Acc B ≥85% ≈ C.")


if __name__ == "__main__":
    main()
