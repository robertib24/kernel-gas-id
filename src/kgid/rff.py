"""Random Fourier Features for the RBF kernel (Rahimi & Recht, 2007).

Bochner: a shift-invariant PSD kernel k(x - y) is the Fourier transform of a
non-negative measure p(w). For k(x, y) = exp(-gamma ||x - y||^2),
p(w) = N(0, 2 gamma I).

    z(x) = sqrt(2 / D) * cos(W^T x + b),   W_ij ~ N(0, 2 gamma),  b_j ~ U[0, 2 pi]

gives E[z(x)^T z(y)] = k(x, y), with error O(1 / sqrt(D)).
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression


class RandomFourierFeatures:
    def __init__(self, gamma: float = 1.0, n_components: int = 512, seed: int | None = 0):
        self.gamma = gamma
        self.n_components = n_components
        self.seed = seed

    def fit(self, X, y=None):
        d = np.asarray(X).shape[1]
        rng = np.random.default_rng(self.seed)
        self.W_ = rng.normal(0.0, np.sqrt(2.0 * self.gamma), size=(d, self.n_components))
        self.b_ = rng.uniform(0.0, 2.0 * np.pi, size=self.n_components)
        return self

    def transform(self, X):
        return np.sqrt(2.0 / self.n_components) * np.cos(np.asarray(X) @ self.W_ + self.b_)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def approx_gram(self, X, Y=None):
        Zx = self.transform(X)
        Zy = Zx if Y is None else self.transform(Y)
        return Zx @ Zy.T


class RFFClassifier:
    """RFF map followed by a linear classifier (approximate kernel machine)."""

    def __init__(self, gamma=1.0, n_components=512, C=1.0, seed=0, linear="svm"):
        self.gamma, self.n_components, self.C, self.seed = gamma, n_components, C, seed
        self.linear = linear

    def fit(self, X, y):
        self.rff_ = RandomFourierFeatures(self.gamma, self.n_components, self.seed).fit(X)
        Z = self.rff_.transform(X)
        if self.linear == "svm":
            self.clf_ = LinearSVC(C=self.C, dual="auto", max_iter=20_000, random_state=self.seed)
        else:
            self.clf_ = LogisticRegression(C=self.C, max_iter=5_000)
        self.clf_.fit(Z, y)
        return self

    def predict(self, X):
        return self.clf_.predict(self.rff_.transform(X))

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
