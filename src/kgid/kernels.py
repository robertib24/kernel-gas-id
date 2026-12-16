"""Kernel functions and Gram matrices (vectorized NumPy).

All kernels take X (n, d) and Y (m, d) and return the (n, m) Gram matrix
K[i, j] = k(x_i, y_j).
"""
from __future__ import annotations

import numpy as np


def linear_kernel(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    Y = X if Y is None else Y
    return X @ Y.T


def sq_dists(X: np.ndarray, Y: np.ndarray | None = None) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at 0 for numerical safety."""
    Y = X if Y is None else Y
    xx = np.einsum("ij,ij->i", X, X)[:, None]
    yy = np.einsum("ij,ij->i", Y, Y)[None, :]
    D = xx + yy - 2.0 * (X @ Y.T)
    np.maximum(D, 0.0, out=D)
    return D


def rbf_kernel(X: np.ndarray, Y: np.ndarray | None = None, gamma: float = 1.0) -> np.ndarray:
    """k(x, y) = exp(-gamma * ||x - y||^2)."""
    return np.exp(-gamma * sq_dists(X, Y))


def poly_kernel(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    degree: int = 3,
    gamma: float = 1.0,
    coef0: float = 1.0,
) -> np.ndarray:
    """k(x, y) = (gamma * <x, y> + coef0)^degree."""
    Y = X if Y is None else Y
    return (gamma * (X @ Y.T) + coef0) ** degree


def make_kernel(name: str, **params):
    """Return a callable k(X, Y) for the named kernel with fixed hyperparameters."""
    name = name.lower()
    if name == "linear":
        return lambda X, Y=None: linear_kernel(X, Y)
    if name == "rbf":
        g = params.get("gamma", 1.0)
        return lambda X, Y=None: rbf_kernel(X, Y, gamma=g)
    if name in ("poly", "polynomial"):
        d = params.get("degree", 3)
        g = params.get("gamma", 1.0)
        c = params.get("coef0", 1.0)
        return lambda X, Y=None: poly_kernel(X, Y, degree=d, gamma=g, coef0=c)
    raise ValueError(f"unknown kernel: {name}")
