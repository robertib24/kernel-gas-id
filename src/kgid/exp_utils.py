"""Shared helpers for experiment scripts: CLI, seeding, result saving, plotting."""
from __future__ import annotations

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[2] / "results"
DEFAULT_SEEDS = (0, 1, 2)


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--synthetic", action="store_true",
                   help="use the synthetic drifting e-nose instead of the UCI data (smoke test)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--train-batches", type=int, nargs="+", default=[1, 2])
    p.add_argument("--out", type=Path, default=None, help="output directory")
    return p


def out_dir(args, name: str) -> Path:
    d = args.out or (RESULTS / (name + ("_synthetic" if args.synthetic else "")))
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def timer():
    t = {"s": 0.0}
    t0 = time.perf_counter()
    yield t
    t["s"] = time.perf_counter() - t0


def save(df: pd.DataFrame, d: Path, name: str, meta: dict | None = None):
    df.to_csv(d / f"{name}.csv", index=False)
    if meta is not None:
        (d / f"{name}_meta.json").write_text(json.dumps(meta, indent=2, default=str))


def summarize(df: pd.DataFrame, by, cols):
    g = df.groupby(by)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def errorband(ax, x, mean, std, label, **kw):
    line, = ax.plot(x, mean, marker="o", ms=3, label=label, **kw)
    ax.fill_between(x, np.asarray(mean) - np.nan_to_num(std), np.asarray(mean) + np.nan_to_num(std),
                    alpha=0.2, color=line.get_color())
    return line
