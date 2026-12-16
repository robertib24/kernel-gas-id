"""Experiment 3 - sensor drift: train on early months, test on each later batch.

Factor changed: test batch (time since calibration). Models are selected once on a
validation split of the training batches, then refit on all training batches and
evaluated on every later batch, which is the untouched held-out test set.

Models: linear SVM (baseline), exact RBF kernel SVM (ours, SMO), RFF + linear SVM.

Besides accuracy per batch, records per-gas recall per batch and confusion matrices
(summed over seeds) to show which gases drift worst and what they are mistaken for.

    python experiments/exp3_drift.py
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from kgid import KernelSVM, RFFClassifier
from kgid.data import GAS_NAMES, N_BATCHES, concat, get_batches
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

    gases = sorted(np.unique(np.concatenate([batches[b][1] for b in batches])))
    gas_label = [GAS_NAMES.get(g, str(g)) for g in gases] if not args.synthetic else [str(g) for g in gases]
    model_names = ["linear_svm", "rbf_svm", "rff_svm"]
    # confusion matrices summed over seeds: per model, per test batch
    cms = {(n, b): np.zeros((len(gases), len(gases)), dtype=int) for n in model_names for b in test_batches}
    rows, chosen, recall_rows = [], [], []
    for seed in args.seeds:
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
        for name in model_names:
            grid = [(None, C) for C in CS] if name == "linear_svm" else list(itertools.product(GAMMAS, CS))
            scores = [(acc(make(name, g, C, args.D, seed).fit(Xtr_s, ytr), Xva_s, yva), g, C) for g, C in grid]
            va, g, C = max(scores, key=lambda r: r[0])
            chosen.append(dict(seed=seed, model=name, gamma=g, C=C, val_acc=va))
            # refit on all training batches with the selected hyperparameters
            scf = StandardScaler().fit(X)
            m = make(name, g, C, args.D, seed).fit(scf.transform(X), y)
            for b in test_batches:
                Xb, yb = batches[b]
                pred = m.predict(scf.transform(Xb))
                rows.append(dict(seed=seed, model=name, batch=b, acc=float(np.mean(pred == yb))))
                cm = confusion_matrix(yb, pred, labels=gases)
                cms[(name, b)] += cm
                for k, gas in enumerate(gases):
                    n_g = int(cm[k].sum())
                    recall_rows.append(dict(seed=seed, model=name, batch=b, gas=gas, n=n_g,
                                            recall=cm[k, k] / n_g if n_g else np.nan))
            mean_acc = np.mean([r["acc"] for r in rows if r["seed"] == seed and r["model"] == name])
            print(f"seed={seed} {name:10s} gamma={g} C={C}  val={va:.3f}  mean drift-test acc={mean_acc:.3f}")

    df, ch = pd.DataFrame(rows), pd.DataFrame(chosen)
    s = summarize(df, ["model", "batch"], ["acc"])
    save(df, d, "raw", meta=vars(args) | {"gammas": GAMMAS, "Cs": CS})
    save(s, d, "summary")
    save(ch, d, "selected_hyperparams")

    rec = pd.DataFrame(recall_rows)
    rec_s = summarize(rec.dropna(subset=["recall"]), ["model", "gas", "batch"], ["recall"])
    save(rec_s, d, "recall_per_gas")
    cm_rows = [dict(model=n, batch=b, true_gas=gases[i], pred_gas=gases[j], count=int(c[i, j]))
               for (n, b), c in cms.items() for i in range(len(gases)) for j in range(len(gases))]
    save(pd.DataFrame(cm_rows), d, "confusion_counts")

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = {"linear_svm": "linear SVM", "rbf_svm": "RBF SVM (SMO, ours)", "rff_svm": f"RFF D={args.D}"}
    for name, grp in s.groupby("model"):
        errorband(ax, grp["batch"], grp["acc_mean"], grp["acc_std"], labels[name])
    ax.set(xlabel="test batch (later = more drift)", ylabel="accuracy",
           title=f"Trained on batches {args.train_batches}, tested on later batches")
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "accuracy_vs_batch.png", dpi=150)

    # per-gas recall vs batch, one panel per model (which gases drift worst)
    fig, axs = plt.subplots(1, len(model_names), figsize=(5 * len(model_names), 4), sharey=True)
    for a, name in zip(axs, model_names):
        for g, lab in zip(gases, gas_label):
            grp = rec_s[(rec_s["model"] == name) & (rec_s["gas"] == g)]
            errorband(a, grp["batch"], grp["recall_mean"], grp["recall_std"], lab)
        a.set(xlabel="test batch", title=labels[name], ylim=(-0.02, 1.02))
    axs[0].set_ylabel("recall")
    axs[-1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(d / "recall_per_gas_vs_batch.png", dpi=150)

    # confusion matrices pooled over early (first half) vs late (second half) test batches
    half = len(test_batches) // 2
    periods = {f"batches {test_batches[0]}-{test_batches[half - 1]}": test_batches[:half],
               f"batches {test_batches[half]}-{test_batches[-1]}": test_batches[half:]}
    fig, axs = plt.subplots(len(model_names), len(periods), figsize=(5 * len(periods), 4.3 * len(model_names)))
    axs = np.atleast_2d(axs)
    for r, name in enumerate(model_names):
        for c, (plabel, bs) in enumerate(periods.items()):
            cm = sum(cms[(name, b)] for b in bs)
            with np.errstate(invalid="ignore", divide="ignore"):
                cmn = cm / cm.sum(1, keepdims=True)
            a = axs[r, c]
            a.imshow(np.nan_to_num(cmn), vmin=0, vmax=1, cmap="Blues")
            for i in range(len(gases)):
                for j in range(len(gases)):
                    if cm[i].sum():
                        a.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                               color="white" if cmn[i, j] > 0.5 else "black")
            a.set_xticks(range(len(gases)), gas_label, rotation=45, ha="right", fontsize=8)
            a.set_yticks(range(len(gases)), gas_label, fontsize=8)
            a.set(title=f"{labels[name]}: {plabel}", xlabel="predicted", ylabel="true")
    fig.tight_layout()
    fig.savefig(d / "confusion_early_vs_late.png", dpi=150)
    print(f"\nresults in {d}")


if __name__ == "__main__":
    main()
