"""Data loading: UCI Gas Sensor Array Drift dataset + a synthetic stand-in.

UCI format (batch1.dat ... batch10.dat), one sample per line, libsvm-like:

    <gas_label> 1:<f1> 2:<f2> ... 128:<f128>

(some mirrors write the header as <gas_label>;<concentration>; both are accepted).

16 MOX sensors x 8 features = 128 features, 6 gases, 10 batches over 36 months.
Gas labels: 1 ethanol, 2 ethylene, 3 ammonia, 4 acetaldehyde, 5 acetone, 6 toluene.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
N_BATCHES = 10
N_FEATURES = 128
GAS_NAMES = {1: "ethanol", 2: "ethylene", 3: "ammonia", 4: "acetaldehyde", 5: "acetone", 6: "toluene"}


def _parse_batch(path: Path):
    X, y, conc = [], [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            head, *feats = line.split()
            # The UCI archive writes a bare label ("1"); other mirrors use "1;10.000"
            # with the concentration in ppmv. Concentration is NaN when absent.
            lab, _, c = head.partition(";")
            c = c or "nan"
            row = np.zeros(N_FEATURES)
            for tok in feats:
                k, v = tok.split(":")
                row[int(k) - 1] = float(v)
            X.append(row)
            y.append(int(float(lab)))
            conc.append(float(c))
    return np.array(X), np.array(y), np.array(conc)


def load_uci(data_dir: Path | str = DATA_DIR):
    """Return dict batch_id -> (X, y). Raises FileNotFoundError with a hint."""
    data_dir = Path(data_dir)
    out = {}
    for b in range(1, N_BATCHES + 1):
        p = data_dir / f"batch{b}.dat"
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run `python data/download.py` first "
                "(or use --synthetic to smoke-test the pipeline)."
            )
        X, y, _ = _parse_batch(p)
        out[b] = (X, y)
    return out


def make_synthetic(n_per_batch=300, n_batches=N_BATCHES, n_classes=6, n_sensors=16,
                   drift=0.15, noise=0.25, seed=0):
    """Synthetic 'e-nose' with nonlinear sensor responses and slow drift.

    Each gas has a latent concentration-response profile; each sensor applies a
    saturating nonlinearity (tanh) to a mix of gas features; drift adds a slowly
    growing per-sensor gain/offset over batches. 8 features per sensor -> 128 dims.
    Only meant for testing the pipeline, not for reporting results.
    """
    rng = np.random.default_rng(seed)
    n_feat_per_sensor = 8
    latent_dim = 6
    protos = rng.normal(0, 1.0, size=(n_classes, latent_dim))
    mix = rng.normal(0, 1.0, size=(latent_dim, n_sensors * n_feat_per_sensor))
    gain_dir = rng.normal(0, 1.0, size=n_sensors * n_feat_per_sensor)
    offs_dir = rng.normal(0, 1.0, size=n_sensors * n_feat_per_sensor)
    out = {}
    for b in range(1, n_batches + 1):
        y = rng.integers(1, n_classes + 1, size=n_per_batch)
        conc = rng.uniform(0.5, 2.0, size=(n_per_batch, 1))
        z = protos[y - 1] * conc + rng.normal(0, noise, size=(n_per_batch, latent_dim))
        # quadratic interaction makes classes not linearly separable
        z = z + 0.6 * np.roll(z, 1, axis=1) * z
        X = np.tanh(z @ mix / np.sqrt(latent_dim))
        t = (b - 1) * drift
        X = X * (1 + t * 0.5 * np.tanh(gain_dir)) + t * 0.3 * offs_dir
        X = X + rng.normal(0, 0.05, size=X.shape)
        out[b] = (X, y)
    return out


def get_batches(synthetic: bool = False, seed: int = 0):
    return make_synthetic(seed=seed) if synthetic else load_uci()


def concat(batches: dict, ids):
    X = np.vstack([batches[i][0] for i in ids])
    y = np.concatenate([batches[i][1] for i in ids])
    return X, y


def split_train_val_test(batches, train_batches, seed, val_size=0.2, test_size=0.2):
    """Stratified random split of the given batches into train / val / test, scaled
    with statistics fitted on the training part only."""
    X, y = concat(batches, train_batches)
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    rel_val = val_size / (1 - test_size)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    return (scaler.transform(X_tr), y_tr, scaler.transform(X_va), y_va,
            scaler.transform(X_te), y_te, scaler)
