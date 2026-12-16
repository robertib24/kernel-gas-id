"""Experiment 1 - effect of the RBF bandwidth gamma (C fixed).

Factor changed: gamma. Everything else fixed (C, data split per seed, scaling).
Measures: train / val / test accuracy, number of support vectors, fit time.
Also draws decision regions on a 2D PCA projection for three gammas.

    python experiments/exp1_bandwidth.py            # UCI data
    python experiments/exp1_bandwidth.py --synthetic
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from kgid import KernelSVM
from kgid.data import get_batches, split_train_val_test
from kgid.exp_utils import base_parser, errorband, out_dir, save, summarize, timer


def main():
    p = base_parser(__doc__)
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--gammas", type=float, nargs="+",
                   default=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])
    args = p.parse_args()
    d = out_dir(args, "exp1_bandwidth")
    batches = get_batches(args.synthetic)

    rows = []
    for seed in args.seeds:
        Xtr, ytr, Xva, yva, Xte, yte, _ = split_train_val_test(batches, args.train_batches, seed)
        for g in args.gammas:
            clf = KernelSVM(C=args.C, kernel="rbf", gamma=g)
            with timer() as t:
                clf.fit(Xtr, ytr)
            rows.append(dict(seed=seed, gamma=g, C=args.C,
                             train_acc=clf.score(Xtr, ytr), val_acc=clf.score(Xva, yva),
                             test_acc=clf.score(Xte, yte),
                             n_sv=clf.n_support_total_, sv_frac=clf.n_support_total_ / len(ytr),
                             fit_s=t["s"]))
            print(f"seed={seed} gamma={g:g}  train={rows[-1]['train_acc']:.3f} "
                  f"val={rows[-1]['val_acc']:.3f}  nSV={rows[-1]['n_sv']}  {t['s']:.1f}s")
    df = pd.DataFrame(rows)
    s = summarize(df, "gamma", ["train_acc", "val_acc", "test_acc", "sv_frac", "fit_s"])
    best = s.loc[s["val_acc_mean"].idxmax()]
    save(df, d, "raw", meta=vars(args) | {"best_gamma_by_val": float(best["gamma"])})
    save(s, d, "summary")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for col, lab in [("train_acc", "train"), ("val_acc", "validation"), ("test_acc", "test (held-out)")]:
        errorband(ax[0], s["gamma"], s[f"{col}_mean"], s[f"{col}_std"], lab)
    ax[0].axvline(best["gamma"], ls="--", c="gray", lw=1)
    ax[0].set(xscale="log", xlabel=r"$\gamma$", ylabel="accuracy", title=f"Accuracy vs bandwidth (C={args.C:g})")
    ax[0].legend()
    errorband(ax[1], s["gamma"], s["sv_frac_mean"], s["sv_frac_std"], "support-vector fraction")
    ax[1].set(xscale="log", xlabel=r"$\gamma$", ylabel="fraction of training set",
              title="Model complexity")
    fig.tight_layout()
    fig.savefig(d / "accuracy_vs_gamma.png", dpi=150)

    # decision regions in 2D PCA space (illustration only)
    Xtr, ytr, *_ = split_train_val_test(batches, args.train_batches, args.seeds[0])
    Z = PCA(2, random_state=0).fit_transform(Xtr)
    Z = (Z - Z.mean(0)) / Z.std(0)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    show = [0.05, 1.0, 30.0]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for a, g in zip(axs, show):
        m = KernelSVM(C=args.C, kernel="rbf", gamma=g).fit(Z, ytr)
        a.contourf(xx, yy, m.predict(grid).reshape(xx.shape), alpha=0.3, cmap="tab10",
                   levels=np.arange(0.5, 7.5))
        a.scatter(Z[:, 0], Z[:, 1], c=ytr, s=4, cmap="tab10", vmin=0.5, vmax=6.5)
        a.set(title=rf"2D PCA, $\gamma$={g:g}, nSV={m.n_support_total_}", xlim=(-3, 3), ylim=(-3, 3))
    fig.tight_layout()
    fig.savefig(d / "decision_regions_pca.png", dpi=150)
    print(f"\nbest gamma by validation: {best['gamma']:g}  -> results in {d}")


if __name__ == "__main__":
    main()
