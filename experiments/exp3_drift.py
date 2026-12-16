"""Experiment 3 - sensor drift: train on early months, test on each later batch.

Factor changed: test batch (time since calibration). Models are selected once on a
validation split of the training batches, then refit on all training batches and
evaluated on every later batch, which is the untouched held-out test set.

Models: linear SVM (baseline), exact RBF kernel SVM (ours, SMO), RFF + linear SVM.

    python experiments/exp3_drift.py
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from kgid import KernelSVM, RFFClassifier
from kgid.data import N_BATCHES, concat, get_batches
from kgid.exp_utils import base_parser, errorband, out_dir, save, summarize

GAMMAS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
CS = [0.1, 1.0, 10.0, 100.0]


def make(name, gamma, C, D, seed):
    if name == "linear_svm":
        return LinearSVC(C=C, dual="auto", max_iter=20_000, random_state=seed)
    if name == "rbf_svm":
        return KernelSVM(C=C, kernel="rbf", gamma=gamma)
    if name == "rff_svm":
        return RFFClassifier(gamma=gamma, n_components=D, C=C, seed=seed)
    raise ValueError(name)


def acc(m, X, y):
    return float(np.mean(m.predict(X) == y))


def main():
    p = base_parser(__doc__)
    p.add_argument("--D", type=int, default=1024)
    args = p.parse_args()
    d = out_dir(args, "exp3_drift")
    batches = get_batches(args.synthetic)
    test_batches = [b for b in range(1, N_BATCHES + 1) if b not in args.train_batches]
    X, y = concat(batches, args.train_batches)

    rows, chosen = [], []
    for seed in args.seeds:
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
        for name in ["linear_svm", "rbf_svm", "rff_svm"]:
            grid = [(None, C) for C in CS] if name == "linear_svm" else list(itertools.product(GAMMAS, CS))
            scores = [(acc(make(name, g, C, args.D, seed).fit(Xtr_s, ytr), Xva_s, yva), g, C) for g, C in grid]
            va, g, C = max(scores, key=lambda r: r[0])
            chosen.append(dict(seed=seed, model=name, gamma=g, C=C, val_acc=va))
            # refit on all training batches with the selected hyperparameters
            scf = StandardScaler().fit(X)
            m = make(name, g, C, args.D, seed).fit(scf.transform(X), y)
            for b in test_batches:
                Xb, yb = batches[b]
                rows.append(dict(seed=seed, model=name, batch=b, acc=acc(m, scf.transform(Xb), yb)))
            mean_acc = np.mean([r["acc"] for r in rows if r["seed"] == seed and r["model"] == name])
            print(f"seed={seed} {name:10s} gamma={g} C={C}  val={va:.3f}  mean drift-test acc={mean_acc:.3f}")

    df, ch = pd.DataFrame(rows), pd.DataFrame(chosen)
    s = summarize(df, ["model", "batch"], ["acc"])
    save(df, d, "raw", meta=vars(args) | {"gammas": GAMMAS, "Cs": CS})
    save(s, d, "summary")
    save(ch, d, "selected_hyperparams")

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = {"linear_svm": "linear SVM", "rbf_svm": "RBF SVM (SMO, ours)", "rff_svm": f"RFF D={args.D}"}
    for name, grp in s.groupby("model"):
        errorband(ax, grp["batch"], grp["acc_mean"], grp["acc_std"], labels[name])
    ax.set(xlabel="test batch (later = more drift)", ylabel="accuracy",
           title=f"Trained on batches {args.train_batches}, tested on later batches")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "accuracy_vs_batch.png", dpi=150)
    print(f"\nresults in {d}")


if __name__ == "__main__":
    main()
