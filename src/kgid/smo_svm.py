"""Soft-margin kernel SVM trained with SMO (from scratch).

Dual problem (labels y_i in {-1, +1}):

    min_a  1/2 a^T Q a - e^T a
    s.t.   0 <= a_i <= C,   y^T a = 0,      Q_ij = y_i y_j K(x_i, x_j)

Working-set selection uses the second-order rule of Fan, Chen & Lin (2005),
the same rule LIBSVM (and therefore sklearn.svm.SVC) uses, so the solution can
be checked against sklearn directly.

Decision function:  f(x) = sum_i a_i y_i K(x_i, x) + b
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .kernels import make_kernel

TAU = 1e-12


@dataclass
class SMOResult:
    alpha: np.ndarray
    b: float
    n_iter: int
    converged: bool
    gap: float
    history: list = field(default_factory=list)


def smo_solve(
    K: np.ndarray,
    y: np.ndarray,
    C: float,
    tol: float = 1e-3,
    max_iter: int = 100_000,
    record_every: int = 0,
    callback: Callable[[int, np.ndarray, np.ndarray, float], None] | None = None,
) -> SMOResult:
    """Solve the SVM dual given a precomputed Gram matrix K and labels y in {-1,+1}.

    tol is the stopping tolerance on the maximal KKT violation m(a) - M(a)
    (same meaning as LIBSVM's eps / sklearn's tol).

    callback(n_steps, alpha, G, gap), if given, is called before every step with the
    current iterate (after n_steps SMO updates), including the final, converged one.
    alpha and G are the solver's live arrays: copy them to keep them. Use
    intercept_from_gradient(alpha, G, y, C) to get the matching intercept b.
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    alpha = np.zeros(n)
    G = -np.ones(n)  # gradient of the dual objective: Q a - e
    diagK = np.diag(K).copy()
    history = []

    converged = False
    gap = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        yG = -y * G  # -y_t * grad_t
        up = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        low = ((y > 0) & (alpha > 0)) | ((y < 0) & (alpha < C))
        if not up.any() or not low.any():
            converged = True
            break

        # i: maximal violating index in I_up
        yG_up = np.where(up, yG, -np.inf)
        i = int(np.argmax(yG_up))
        m = yG_up[i]
        M = np.min(np.where(low, yG, np.inf))
        gap = m - M
        if record_every and it % record_every == 0:
            history.append((it, gap, _dual_objective(alpha, G)))
        if callback is not None:
            callback(it - 1, alpha, G, float(gap))
        if gap < tol:
            converged = True
            break

        # j: second-order selection among t in I_low with -y_t G_t < m
        bvec = m - yG  # > 0 for candidates
        cand = low & (bvec > 0)
        a_curv = diagK[i] + diagK - 2.0 * K[i]
        a_curv = np.where(a_curv > 0, a_curv, TAU)
        score = np.where(cand, -(bvec**2) / a_curv, np.inf)
        j = int(np.argmin(score))

        # Step along u = y_i e_i - y_j e_j (keeps y^T a = 0).
        # f(a + t u) has slope -b and curvature a_ij, so t* = b / a_ij.
        t = bvec[j] / a_curv[j]
        t_max_i = (C - alpha[i]) if y[i] > 0 else alpha[i]
        t_max_j = alpha[j] if y[j] > 0 else (C - alpha[j])
        t = min(t, t_max_i, t_max_j)

        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        # clean tiny float noise at the bounds
        for k in (i, j):
            if alpha[k] < 1e-12:
                alpha[k] = 0.0
            elif alpha[k] > C - 1e-12:
                alpha[k] = C

        # Gradient update: dG = Q u t = t * y * (K[:, i] - K[:, j])
        G += t * y * (K[:, i] - K[:, j])

    b = -_compute_rho(alpha, G, y, C)
    return SMOResult(alpha=alpha, b=b, n_iter=it, converged=converged, gap=float(gap), history=history)


def _dual_objective(alpha: np.ndarray, G: np.ndarray) -> float:
    # 1/2 a^T Q a - e^T a = 1/2 a^T (G + e) - e^T a = 1/2 a^T (G - e)
    return float(0.5 * alpha @ (G - 1.0))


def intercept_from_gradient(alpha, G, y, C) -> float:
    """Intercept b of the iterate (alpha, G = Q alpha - e); b = -rho."""
    return -_compute_rho(alpha, G, np.asarray(y, dtype=float), C)


def _compute_rho(alpha, G, y, C) -> float:
    """Offset rho (decision = sum a_i y_i K - rho), as in LIBSVM's calculate_rho."""
    yG = y * G
    free = (alpha > 0) & (alpha < C)
    if free.any():
        return float(np.mean(yG[free]))
    ub, lb = np.inf, -np.inf
    at_upper = alpha >= C
    at_lower = alpha <= 0
    # bounded at C
    ub = min(ub, np.min(yG[at_upper & (y < 0)], initial=np.inf))
    lb = max(lb, np.max(yG[at_upper & (y > 0)], initial=-np.inf))
    # bounded at 0
    ub = min(ub, np.min(yG[at_lower & (y > 0)], initial=np.inf))
    lb = max(lb, np.max(yG[at_lower & (y < 0)], initial=-np.inf))
    return float((ub + lb) / 2.0)


def kkt_violation(alpha, y, K, b, C, eps=1e-3) -> float:
    """Max violation of the primal-dual KKT conditions, using margins y_i f(x_i).

      a_i = 0      ->  y_i f(x_i) >= 1
      0 < a_i < C  ->  y_i f(x_i) == 1
      a_i = C      ->  y_i f(x_i) <= 1
    """
    f = K @ (alpha * y) + b
    yf = y * f
    lower = alpha <= eps * C * 1e-3
    upper = alpha >= C * (1 - 1e-9)
    free = ~(lower | upper)
    v = np.zeros_like(yf)
    v[lower] = np.maximum(0.0, 1.0 - yf[lower])
    v[upper] = np.maximum(0.0, yf[upper] - 1.0)
    v[free] = np.abs(yf[free] - 1.0)
    return float(v.max(initial=0.0))


class BinarySVM:
    """Binary kernel SVM. y must be in {-1, +1}."""

    def __init__(self, C=1.0, kernel="rbf", tol=1e-3, max_iter=100_000, **kernel_params):
        self.C = C
        self.kernel_name = kernel
        self.kernel_params = kernel_params
        self.kernel = make_kernel(kernel, **kernel_params)
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y, K=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if not set(np.unique(y)) <= {-1.0, 1.0}:
            raise ValueError("labels must be in {-1, +1}")
        K = self.kernel(X) if K is None else K
        res = smo_solve(K, y, self.C, tol=self.tol, max_iter=self.max_iter)
        sv = res.alpha > 0
        self.result_ = res
        self.support_ = np.flatnonzero(sv)
        self.support_vectors_ = X[sv]
        self.dual_coef_ = (res.alpha * y)[sv]  # a_i y_i
        self.intercept_ = res.b
        return self

    def decision_function(self, X, K_test=None):
        if K_test is None:
            K_test = self.kernel(np.asarray(X, dtype=float), self.support_vectors_)
        return K_test @ self.dual_coef_ + self.intercept_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)


class KernelSVM:
    """Multiclass kernel SVM, one-vs-rest on top of BinarySVM.

    The training Gram matrix is computed once and shared by all binary problems.
    Memory: n^2 * 8 bytes (n = 5000 -> 200 MB).
    """

    def __init__(self, C=1.0, kernel="rbf", tol=1e-3, max_iter=100_000, **kernel_params):
        self.C = C
        self.kernel_name = kernel
        self.kernel_params = kernel_params
        self.kernel = make_kernel(kernel, **kernel_params)
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = self.kernel(X)
        self.X_train_ = X
        self.models_ = []
        for c in self.classes_:
            yb = np.where(y == c, 1.0, -1.0)
            m = BinarySVM(C=self.C, kernel=self.kernel_name, tol=self.tol,
                          max_iter=self.max_iter, **self.kernel_params)
            m.fit(X, yb, K=K)
            self.models_.append(m)
        sv = np.zeros(len(X), dtype=bool)
        for m in self.models_:
            sv[m.support_] = True
        self.support_ = np.flatnonzero(sv)
        self.n_support_total_ = int(sv.sum())
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        # one kernel evaluation against the union of SVs, then slice per model
        Ks = self.kernel(X, self.X_train_[self.support_])
        pos = {idx: k for k, idx in enumerate(self.support_)}
        out = np.empty((X.shape[0], len(self.models_)))
        for c, m in enumerate(self.models_):
            cols = [pos[i] for i in m.support_]
            out[:, c] = Ks[:, cols] @ m.dual_coef_ + m.intercept_
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
