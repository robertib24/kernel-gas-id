#!/usr/bin/env python3
"""Live 3D demo of kernel-gas-id: the project's own algorithms behind a small local web app.

    python demo/server.py                  # opens http://127.0.0.1:8765 in your browser
    python demo/server.py --synthetic      # no dataset needed (synthetic drifting e-nose)
    python demo/server.py --port 9000 --no-browser

One scene per experiment, all computed here by the code in src/kgid:
  1. Kernel landscape  - an RBF SVM trained by our SMO solver on a 2D view of the data;
                         every slider change re-solves the dual, and the SMO iterates are
                         replayed so you can watch the optimiser work
  2. Random features   - the exact RBF Gram matrix next to its Random Fourier estimate
  3. Sensor drift      - linear / RBF (ours) / RFF models trained on batches 1-2 and replayed
                         over all ten batches (36 months)

Standard-library HTTP server plus the project's requirements; no internet needed.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import threading
import time
import traceback
import warnings
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install -e .`

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from kgid import KernelSVM, RandomFourierFeatures, RFFClassifier, rbf_kernel  # noqa: E402
from kgid.data import GAS_NAMES, concat, load_uci, make_synthetic  # noqa: E402
from kgid.smo_svm import intercept_from_gradient, smo_solve  # noqa: E402

TRAIN_BATCHES = (1, 2)
# Months covered by each batch of the UCI recordings (Vergara et al., 2012).
MONTHS = {1: (1, 2), 2: (3, 10), 3: (11, 13), 4: (14, 15), 5: (16, 16), 6: (17, 20),
          7: (21, 21), 8: (22, 23), 9: (24, 30), 10: (36, 36)}

LANDSCAPE_POINTS = 900       # training samples shown (and used) in the 2D landscape
LANDSCAPE_GRID = 96          # decision function sampled on a 96 x 96 grid
LANDSCAPE_MAX_STEPS = 40_000
RFF_PER_GAS = 10             # Gram-matrix scene: 10 samples per gas -> 60 x 60 matrix
RFF_GAMMA = 0.03             # best bandwidth of experiment 1 (and the gamma of experiment 2)
RFF_D_MAX = 4096

# Drift models: hyper-parameters picked by experiment 3's validation search (majority choice).
DRIFT_MODELS = {
    "linear": dict(label="Linear SVM", params="C = 1",
                   make=lambda: LinearSVC(C=1.0, dual="auto", max_iter=20_000, random_state=0)),
    "rbf": dict(label="RBF SVM (ours, SMO)", params="γ = 0.003, C = 100",
                make=lambda: KernelSVM(C=100.0, kernel="rbf", gamma=0.003)),
    "rff": dict(label="RFF + linear SVM", params="γ = 0.001, D = 1024, C = 100",
                make=lambda: RFFClassifier(gamma=0.001, n_components=1024, C=100.0, seed=0)),
}


def b64(a, dtype="<f4") -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def month_label(b: int) -> str:
    lo, hi = MONTHS[b]
    return f"month {lo}" if lo == hi else f"months {lo} to {hi}"


class Demo:
    def __init__(self, synthetic: bool = False):
        if synthetic:
            batches, source = make_synthetic(seed=0), "synthetic"
        else:
            try:
                batches, source = load_uci(), "uci"
            except FileNotFoundError as e:
                print(f"  ! {e}\n  ! falling back to the synthetic e-nose (pipeline demo only)")
                batches, source = make_synthetic(seed=0), "synthetic"
        self.batches, self.source = batches, source
        self.batch_ids = sorted(batches)
        self.gases = sorted(int(g) for g in np.unique(np.concatenate([y for _, y in batches.values()])))
        Xtr, ytr = concat(batches, TRAIN_BATCHES)
        self.ytr = ytr.astype(int)
        self.scaler = StandardScaler().fit(Xtr)
        self.Ztr = self.scaler.transform(Xtr)
        self._prep_landscape()
        self._prep_rff()
        self._drift = None
        self._drift_lock = threading.Lock()
        threading.Thread(target=self.drift, daemon=True).start()  # warm up in the background

    # ------------------------------------------------------------------ meta
    def gas_name(self, g: int) -> str:
        return GAS_NAMES.get(g, f"gas {g}") if self.source == "uci" else f"gas {g}"

    def meta(self) -> dict:
        batches = []
        for b in self.batch_ids:
            if self.source == "uci":
                lo, hi = MONTHS[b]
                label, month = month_label(b), (lo + hi) / 2
            else:
                label, month = f"batch {b}", 3.6 * b
            batches.append(dict(id=b, n=int(len(self.batches[b][1])), label=label, month=month,
                                train=b in TRAIN_BATCHES))
        return dict(
            source=self.source,
            n_samples=int(sum(len(y) for _, y in self.batches.values())),
            n_features=int(self.Ztr.shape[1]),
            gases=[dict(id=g, name=self.gas_name(g)) for g in self.gases],
            batches=batches,
            train_batches=list(TRAIN_BATCHES),
            landscape=dict(
                xy=b64(self.L_xy), labels=b64(self.L_y, "u1"),
                domain=dict(lo=self.L_lo.tolist(), hi=self.L_hi.tolist(), n=LANDSCAPE_GRID),
                defaults=dict(gas=self.gases[0], gamma=1.0, C=10.0),
                explained=float(self.L_explained),
            ),
            drift_models={k: dict(label=v["label"], params=v["params"]) for k, v in DRIFT_MODELS.items()},
        )

    # ------------------------------------------------------------------ scene 1: landscape
    def _prep_landscape(self, seed=0):
        pca = PCA(2, random_state=0).fit(self.Ztr)
        Z = pca.transform(self.Ztr)
        Z = (Z - Z.mean(0)) / Z.std(0)
        lo = np.percentile(Z, 0.5, axis=0) - 0.6
        hi = np.percentile(Z, 99.5, axis=0) + 0.6
        inside = np.flatnonzero(np.all((Z > lo) & (Z < hi), axis=1))
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(inside, size=min(LANDSCAPE_POINTS, len(inside)), replace=False))
        self.L_xy, self.L_y = Z[idx], self.ytr[idx]
        self.L_lo, self.L_hi = lo, hi
        self.L_explained = pca.explained_variance_ratio_.sum()
        gx = np.linspace(lo[0], hi[0], LANDSCAPE_GRID)
        gy = np.linspace(lo[1], hi[1], LANDSCAPE_GRID)
        GX, GY = np.meshgrid(gx, gy)                 # grid index = row (y) * n + col (x)
        self.L_grid = np.c_[GX.ravel(), GY.ravel()]

    @lru_cache(maxsize=96)
    def landscape(self, gas: int, gamma: float, C: float) -> dict:
        X = self.L_xy
        y = np.where(self.L_y == gas, 1.0, -1.0)
        t0 = time.perf_counter()
        K = rbf_kernel(X, gamma=gamma)
        frames = []                                   # (steps, alpha, b, gap) at geometric steps
        nxt = [0]

        def snapshot(n, alpha, G, gap):
            if n >= nxt[0]:
                frames.append((n, alpha.astype(np.float32), intercept_from_gradient(alpha, G, y, C), gap))
                nxt[0] = max(n + 1, int(n * 1.2))

        res = smo_solve(K, y, C, tol=1e-3, max_iter=LANDSCAPE_MAX_STEPS, callback=snapshot)
        solve_s = time.perf_counter() - t0
        steps = res.n_iter - 1 if res.converged else res.n_iter
        if frames and frames[-1][0] == steps:
            frames.pop()
        frames.append((steps, res.alpha.astype(np.float32), res.b, res.gap))

        A = np.stack([f[1] for f in frames], axis=1).astype(float) * y[:, None]   # n x F, alpha_i y_i
        bs = np.array([f[2] for f in frames])
        Fgrid = rbf_kernel(self.L_grid, X, gamma=gamma) @ A + bs             # grid x F
        Fpts = K @ A + bs                                                      # points x F
        dual = 0.5 * np.einsum("if,ij,jf->f", A, K, A) - A.T @ y               # 1/2 a'Qa - e'a
        out = []
        for k, (n, alpha, b, gap) in enumerate(frames):
            sv = alpha > 0
            free = sv & (alpha < C * (1 - 1e-6))
            out.append(dict(n=int(n), gap=float(gap) if np.isfinite(gap) else None, b=float(b),
                            nsv=int(sv.sum()), nfree=int(free.sum()), dual=float(dual[k]),
                            f=b64(Fgrid[:, k]), fp=b64(Fpts[:, k]), alpha=b64(alpha)))
        final_pred = np.where(Fpts[:, -1] >= 0, 1.0, -1.0)
        return dict(gas=gas, gamma=gamma, C=C, frames=out, steps=int(steps),
                    converged=bool(res.converged), tol=1e-3, max_steps=LANDSCAPE_MAX_STEPS,
                    train_acc=float(np.mean(final_pred == y)), n_pos=int((y > 0).sum()),
                    solve_ms=solve_s * 1e3, total_ms=(time.perf_counter() - t0) * 1e3)

    # ------------------------------------------------------------------ scene 2: random features
    def _prep_rff(self, seed=0):
        rng = np.random.default_rng(seed)
        idx = np.concatenate([
            np.sort(rng.choice(np.flatnonzero(self.ytr == g), min(RFF_PER_GAS, int((self.ytr == g).sum())),
                               replace=False))
            for g in self.gases])
        X, y = self.Ztr[idx], self.ytr[idx]
        # Grouped by gas; inside each block, similar samples placed next to each other (optimal leaf
        # ordering of an average-linkage tree on the kernel distance) so the matrix reads as a surface.
        K = rbf_kernel(X, gamma=RFF_GAMMA)
        order = []
        for g in self.gases:
            ii = np.flatnonzero(y == g)
            if len(ii) > 2:
                dist = squareform(np.sqrt(np.maximum(0.0, 2.0 - 2.0 * K[np.ix_(ii, ii)])), checks=False)
                ii = ii[leaves_list(optimal_leaf_ordering(linkage(dist, "average"), dist))]
            order.extend(ii)
        self.R_X, self.R_y = X[order], y[order]
        self.R_K = rbf_kernel(self.R_X, gamma=RFF_GAMMA)
        # Gram error vs D, averaged over seeds (the measured curve of the chart)
        Ds = [2 ** k for k in range(13)]
        errs = np.array([[np.abs(self._rff_gram(s, D) - self.R_K).mean() for D in Ds] for s in range(1, 9)])
        self.R_curve = dict(D=Ds, mae=errs.mean(0).tolist(), std=errs.std(0).tolist())
        self.R_exp2 = self._read_exp2()

    def _rff_cos(self, seed: int) -> np.ndarray:
        rff = RandomFourierFeatures(RFF_GAMMA, RFF_D_MAX, seed=seed).fit(self.R_X)
        return np.cos(self.R_X @ rff.W_ + rff.b_)    # z(x) = sqrt(2/D) * this, first D columns

    def _rff_gram(self, seed: int, D: int) -> np.ndarray:
        c = self._rff_cos(seed)[:, :D]
        return (2.0 / D) * c @ c.T

    def _read_exp2(self):
        """Accuracy vs D measured by experiment 2, if it was run with the same gamma."""
        d = ROOT / "results" / ("exp2_rff_dimension" + ("_synthetic" if self.source == "synthetic" else ""))
        try:
            meta = json.loads((d / "raw_meta.json").read_text(encoding="utf-8"))
            if abs(float(meta["gamma"]) - RFF_GAMMA) > 1e-12:
                return None
            import pandas as pd
            s = pd.read_csv(d / "summary.csv")
            ex = pd.read_csv(d / "exact_svm.csv")
            return dict(D=s["D"].astype(int).tolist(), test_acc=s["test_acc_mean"].tolist(),
                        fit_s=s["fit_s_mean"].tolist(), exact_test_acc=float(ex["test_acc"].mean()),
                        exact_fit_s=float(ex["fit_s"].mean()))
        except (OSError, KeyError, ValueError):
            return None

    @lru_cache(maxsize=8)
    def rff(self, seed: int) -> dict:
        c = self._rff_cos(seed)
        return dict(seed=seed, gamma=RFF_GAMMA, n=len(self.R_y), d_max=RFF_D_MAX,
                    labels=self.R_y.tolist(), K=b64(self.R_K),
                    cos=b64(c.T),                     # feature-major: D_max x n
                    curve=self.R_curve, exp2=self.R_exp2)

    # ------------------------------------------------------------------ scene 3: drift
    def drift(self) -> dict:
        with self._drift_lock:
            if self._drift is None:
                self._drift = self._compute_drift()
        return self._drift

    def _compute_drift(self) -> dict:
        t0 = time.perf_counter()
        ids = self.batch_ids
        X, y = concat(self.batches, ids)
        y = y.astype(int)
        bid = np.concatenate([np.full(len(self.batches[b][1]), b) for b in ids])
        Z = self.scaler.transform(X)

        # Display only: the 3 most class-separating directions of the training batches (LDA),
        # unit spread on the training data, heavy tails compressed with asinh.
        lda = LinearDiscriminantAnalysis(n_components=3).fit(self.Ztr, self.ytr)
        P = lda.transform(Z) / lda.transform(self.Ztr).std(0)
        P = 1.6 * np.arcsinh(P / 1.6) * 1.45
        P[:, 1] *= 0.85                                # slightly flatter: reads better in perspective

        models = {}
        for key, spec in DRIFT_MODELS.items():
            m = spec["make"]()
            t1 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m.fit(self.Ztr, self.ytr)
            fit_s = time.perf_counter() - t1
            pred = np.empty_like(y)
            for b in ids:                               # chunked: the RBF test kernel is n_test x n_sv
                sel = bid == b
                pred[sel] = m.predict(Z[sel])
            acc, recall, conf = [], [], []
            for b in ids:
                sel = bid == b
                acc.append(float(np.mean(pred[sel] == y[sel])))
                cm = np.zeros((len(self.gases), len(self.gases)), dtype=int)
                for i, g in enumerate(self.gases):
                    for j, h in enumerate(self.gases):
                        cm[i, j] = int(np.sum(sel & (y == g) & (pred == h)))
                conf.append(cm.tolist())
                recall.append([float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None
                               for i in range(len(self.gases))])
            models[key] = dict(label=spec["label"], params=spec["params"], fit_s=fit_s,
                               pred=b64(pred, "u1"), acc=acc, recall=recall, confusion=conf)
            print(f"  drift model {spec['label']:<22s} fit {fit_s:5.2f}s   "
                  f"mean acc batches 3-10: {np.mean(acc[2:]):.3f}")

        centroids = {}
        for g in self.gases:
            centroids[g] = [np.median(P[(bid == b) & (y == g)], axis=0).round(4).tolist()
                            if np.any((bid == b) & (y == g)) else None for b in ids]
        print(f"  drift scene ready in {time.perf_counter() - t0:.1f}s")
        return dict(pos=b64(P), labels=b64(y, "u1"), batch=b64(bid, "u1"), n=int(len(y)),
                    models=models, centroids=centroids, gases=self.gases)


# ---------------------------------------------------------------------- HTTP
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
        ".json": "application/json", ".ico": "image/x-icon"}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        server_version = "kgid-demo"

        def log_message(self, fmt, *args):     # keep the terminal quiet during a talk
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, separators=(",", ":")).encode("utf-8"), MIME[".json"])

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/api/meta":
                    return self._json(demo.meta())
                if url.path == "/api/landscape":
                    gas = int(q.get("gas", demo.gases[0]))
                    if gas not in demo.gases:
                        return self._json({"error": f"unknown gas {gas}"}, 400)
                    gamma = float(f"{clamp(float(q.get('gamma', 1.0)), 1e-3, 1e3):.4g}")
                    C = float(f"{clamp(float(q.get('C', 10.0)), 1e-3, 1e4):.4g}")
                    return self._json(demo.landscape(gas, gamma, C))
                if url.path == "/api/rff":
                    return self._json(demo.rff(int(clamp(int(q.get("seed", 0)), 0, 10_000))))
                if url.path == "/api/drift":
                    return self._json(demo.drift())
                if url.path.startswith("/api/"):
                    return self._json({"error": "not found"}, 404)
                return self._static(url.path)
            except (ValueError, TypeError) as e:
                return self._json({"error": f"bad request: {e}"}, 400)
            except Exception as e:                       # noqa: BLE001 - report, keep serving
                traceback.print_exc()
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def _static(self, path: str):
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            f = (STATIC / rel).resolve()
            if not f.is_relative_to(STATIC) or not f.is_file():
                return self._send(404, b"not found", "text/plain; charset=utf-8")
            self._send(200, f.read_bytes(), MIME.get(f.suffix.lower(), "application/octet-stream"))

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765, help="port (the next free one is used if taken)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--synthetic", action="store_true", help="use the synthetic drifting e-nose")
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = p.parse_args()

    print("\n  kernel-gas-id live demo")
    t0 = time.perf_counter()
    demo = Demo(synthetic=args.synthetic)
    src = ("UCI gas sensor array drift" if demo.source == "uci" else "synthetic drifting e-nose")
    print(f"  data: {src}, {sum(len(y) for _, y in demo.batches.values()):,} samples "
          f"(ready in {time.perf_counter() - t0:.1f}s)")

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer((args.host, port), make_handler(demo))
            break
        except OSError:
            continue
    if server is None:
        raise SystemExit(f"no free port in {args.port}-{args.port + 19}")
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{server.server_port}/"
    print(f"  open {url}   (Ctrl+C to stop)\n")
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  bye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
