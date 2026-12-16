"""Verification of the from-scratch implementation against references."""
import numpy as np
import pytest
from sklearn.datasets import make_moons, make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from kgid import (BinarySVM, KernelSVM, RandomFourierFeatures, kkt_violation,
                  poly_kernel, rbf_kernel)


@pytest.fixture
def moons():
    X, y = make_moons(n_samples=300, noise=0.25, random_state=0)
    return StandardScaler().fit_transform(X), np.where(y == 1, 1.0, -1.0)


# ---------- kernels ----------

def test_rbf_matches_bruteforce():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(20, 5)), rng.normal(size=(15, 5))
    K = rbf_kernel(X, Y, gamma=0.3)
    ref = np.array([[np.exp(-0.3 * np.sum((x - y) ** 2)) for y in Y] for x in X])
    np.testing.assert_allclose(K, ref, atol=1e-12)


@pytest.mark.parametrize("kfun", [lambda X: rbf_kernel(X, gamma=0.5),
                                  lambda X: poly_kernel(X, degree=3, gamma=0.2, coef0=1.0)])
def test_gram_symmetric_psd(kfun):
    X = np.random.default_rng(1).normal(size=(80, 6))
    K = kfun(X)
    np.testing.assert_allclose(K, K.T, atol=1e-10)
    assert np.linalg.eigvalsh(K).min() > -1e-8 * np.abs(K).max()


# ---------- SMO SVM ----------

@pytest.mark.parametrize("C,gamma", [(1.0, 0.5), (10.0, 2.0), (0.1, 0.1)])
def test_smo_matches_sklearn(moons, C, gamma):
    X, y = moons
    ours = BinarySVM(C=C, kernel="rbf", gamma=gamma, tol=1e-4).fit(X, y)
    ref = SVC(C=C, kernel="rbf", gamma=gamma, tol=1e-4).fit(X, y)
    f_ours = ours.decision_function(X)
    f_ref = ref.decision_function(X)
    # sklearn's sign convention: positive -> classes_[1] = +1
    np.testing.assert_allclose(f_ours, f_ref, atol=5e-3)
    assert np.mean(np.sign(f_ours) == np.sign(f_ref)) > 0.99
    # same support set up to points sitting exactly on alpha ~ 0
    assert abs(len(ours.support_) - len(ref.support_)) <= 2
    assert np.isclose(ours.intercept_, ref.intercept_[0], atol=5e-3)


def test_kkt_conditions(moons):
    X, y = moons
    C = 1.0
    m = BinarySVM(C=C, kernel="rbf", gamma=1.0, tol=1e-5).fit(X, y)
    K = rbf_kernel(X, gamma=1.0)
    a = m.result_.alpha
    assert m.result_.converged
    assert np.all(a >= 0) and np.all(a <= C)
    assert abs(a @ y) < 1e-8                      # equality constraint
    assert kkt_violation(a, y, K, m.intercept_, C) < 1e-3


def test_smo_callback_reports_iterates(moons):
    from kgid.smo_svm import intercept_from_gradient, smo_solve
    X, y = moons
    K = rbf_kernel(X, gamma=1.0)
    seen = []
    res = smo_solve(K, y, 1.0, tol=1e-4,
                    callback=lambda n, a, G, gap: seen.append((n, a.copy(), G.copy(), gap)))
    steps = [n for n, *_ in seen]
    assert steps == list(range(len(seen)))                 # once per step, starting at 0
    assert np.all(seen[0][1] == 0)                          # starts from alpha = 0
    n, a, G, gap = seen[-1]                                 # last call = converged iterate
    assert res.converged and gap < 1e-4
    np.testing.assert_array_equal(a, res.alpha)
    assert np.isclose(intercept_from_gradient(a, G, y, 1.0), res.b)


def test_linear_kernel_primal_weights():
    """With a linear kernel, w = sum a_i y_i x_i must match sklearn's coef_."""
    X, y = make_classification(n_samples=200, n_features=4, n_informative=3,
                               n_redundant=0, random_state=0)
    X = StandardScaler().fit_transform(X)
    y = np.where(y == 1, 1.0, -1.0)
    m = BinarySVM(C=0.5, kernel="linear", tol=1e-5).fit(X, y)
    w = m.dual_coef_ @ m.support_vectors_
    ref = SVC(C=0.5, kernel="linear", tol=1e-5).fit(X, y)
    np.testing.assert_allclose(w, ref.coef_[0], atol=5e-3)


def test_multiclass_ovr():
    X, y = make_classification(n_samples=400, n_features=10, n_informative=6,
                               n_classes=4, n_clusters_per_class=1, random_state=0)
    X = StandardScaler().fit_transform(X)
    clf = KernelSVM(C=1.0, kernel="rbf", gamma=0.1).fit(X, y)
    ref = SVC(C=1.0, kernel="rbf", gamma=0.1, decision_function_shape="ovr").fit(X, y)
    assert clf.score(X, y) > 0.9
    assert np.mean(clf.predict(X) == ref.predict(X)) > 0.9


# ---------- RFF ----------

def test_rff_unbiased_and_converges():
    X = np.random.default_rng(2).normal(size=(100, 8)) * 0.5
    K = rbf_kernel(X, gamma=0.2)
    errs = []
    for D in [64, 256, 1024, 4096]:
        e = [np.abs(RandomFourierFeatures(0.2, D, seed=s).fit(X).approx_gram(X) - K).mean()
             for s in range(5)]
        errs.append(np.mean(e))
    assert all(a > b for a, b in zip(errs, errs[1:]))          # monotone decrease
    # error ~ 1/sqrt(D): x64 in D -> ~x8 smaller (allow slack)
    assert 5 < errs[0] / errs[-1] < 12


# ---------- data ----------

def test_parse_batch_both_header_formats(tmp_path):
    from kgid.data import N_FEATURES, _parse_batch
    feats = " ".join(f"{k}:{k * 0.5}" for k in range(1, N_FEATURES + 1))
    p = tmp_path / "batch1.dat"
    p.write_text(f"3 {feats}\n\n5;12.5 {feats}\n")
    X, y, conc = _parse_batch(p)
    assert X.shape == (2, N_FEATURES)
    np.testing.assert_array_equal(y, [3, 5])
    np.testing.assert_allclose(X[0], np.arange(1, N_FEATURES + 1) * 0.5)
    assert np.isnan(conc[0]) and conc[1] == 12.5
