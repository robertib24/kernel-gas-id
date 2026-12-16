"""Experiment 2 - Random Fourier Features: approximation quality vs dimension D.

Factor changed: number of random features D (gamma and C fixed).
Measures: Gram approximation error (mean abs, relative Frobenius), val/test accuracy,
fit time; the exact kernel SVM is the reference line. Checks the O(1/sqrt(D)) rate.

    python experiments/exp2_rff_dimension.py --gamma 0.01
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kgid import KernelSVM, RandomFourierFeatures, RFFClassifier, rbf_kernel
from kgid.data import get_batches, split_train_val_test
from kgid.exp_utils import base_parser, errorband, out_dir, save, summarize, timer


def main():
    p = base_parser(__doc__)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--C", type=float, default=10.0)
    p.add_argument("--dims", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    p.add_argument("--gram-sample", type=int, default=500)
    args = p.parse_args()
    d = out_dir(args, "exp2_rff_dimension")
    batches = get_batches(args.synthetic)

    rows, exact = [], []
    for seed in args.seeds:
        Xtr, ytr, Xva, yva, Xte, yte, _ = split_train_val_test(batches, args.train_batches, seed)
        ex = KernelSVM(C=args.C, kernel="rbf", gamma=args.gamma)
        with timer() as t:
            ex.fit(Xtr, ytr)
        exact.append(dict(seed=seed, val_acc=ex.score(Xva, yva), test_acc=ex.score(Xte, yte), fit_s=t["s"]))

        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Xtr), size=min(args.gram_sample, len(Xtr)), replace=False)
        Xs = Xtr[idx]
        K = rbf_kernel(Xs, gamma=args.gamma)
        for D in args.dims:
            rff = RandomFourierFeatures(args.gamma, D, seed=seed).fit(Xs)
            Kh = rff.approx_gram(Xs)
            clf = RFFClassifier(gamma=args.gamma, n_components=D, C=args.C, seed=seed)
            with timer() as t:
                clf.fit(Xtr, ytr)
            rows.append(dict(seed=seed, D=D,
                             gram_mae=float(np.abs(Kh - K).mean()),
                             gram_rel_fro=float(np.linalg.norm(Kh - K) / np.linalg.norm(K)),
                             val_acc=clf.score(Xva, yva), test_acc=clf.score(Xte, yte), fit_s=t["s"]))
            print(f"seed={seed} D={D:5d}  MAE={rows[-1]['gram_mae']:.4f}  "
                  f"val={rows[-1]['val_acc']:.3f}  {t['s']:.2f}s")

    df, ex = pd.DataFrame(rows), pd.DataFrame(exact)
    s = summarize(df, "D", ["gram_mae", "gram_rel_fro", "val_acc", "test_acc", "fit_s"])
    # fit log(err) = a + slope * log(D); theory: slope = -0.5
    slope = float(np.polyfit(np.log(s["D"]), np.log(s["gram_mae_mean"]), 1)[0])
    save(df, d, "raw", meta=vars(args) | {"loglog_slope_gram_mae": slope})
    save(s, d, "summary")
    save(ex, d, "exact_svm")

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    errorband(ax[0], s["D"], s["gram_mae_mean"], s["gram_mae_std"], "measured")
    ref = s["gram_mae_mean"].iloc[0] * np.sqrt(s["D"].iloc[0] / s["D"])
    ax[0].plot(s["D"], ref, "k--", lw=1, label=r"$\propto 1/\sqrt{D}$")
    ax[0].set(xscale="log", yscale="log", xlabel="D", ylabel="mean |K̂ - K|",
              title=f"Gram approximation (slope {slope:.2f})")
    ax[0].legend()
    errorband(ax[1], s["D"], s["val_acc_mean"], s["val_acc_std"], "RFF + linear SVM (val)")
    errorband(ax[1], s["D"], s["test_acc_mean"], s["test_acc_std"], "RFF + linear SVM (test)")
    ax[1].axhline(ex["test_acc"].mean(), c="k", ls="--", lw=1, label="exact RBF SVM (test)")
    ax[1].set(xscale="log", xlabel="D", ylabel="accuracy", title="Accuracy vs D")
    ax[1].legend()
    errorband(ax[2], s["D"], s["fit_s_mean"], s["fit_s_std"], "RFF fit time")
    ax[2].axhline(ex["fit_s"].mean(), c="k", ls="--", lw=1, label="exact SVM (SMO)")
    ax[2].set(xscale="log", yscale="log", xlabel="D", ylabel="seconds", title="Training cost")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(d / "rff_vs_dimension.png", dpi=150)
    print(f"\nlog-log slope of Gram error: {slope:.3f} (theory -0.5) -> results in {d}")


if __name__ == "__main__":
    main()
