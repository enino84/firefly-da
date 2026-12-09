"""Shared by the experiments: configuration from the environment, the climatology, a process pool.

    QUICK=1      a few seeds and short runs, to check that everything works (about a minute)
    WORKERS=4    processes (default: all cores but one)
    OPS=...      operators, comma separated (default: linear,power3,power5,power7,power9,quad,sin)
    METHODS=...  methods, comma separated (default: all eight)
    SAVE_ENS=0   EXP-02 only: do not write the per-run records with the ensembles
"""
import os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from fireflyda import lorenz96 as l96, operators, analysis   # noqa: E402

QUICK = os.environ.get("QUICK", "0") == "1"
WORKERS = int(os.environ.get("WORKERS", max(1, (os.cpu_count() or 2) - 1)))
OPS = os.environ.get("OPS", "linear,power3,power5,power7,power9,quad,sin").split(",")
METHODS = os.environ.get("METHODS", ",".join(analysis.METHODS)).split(",")


def out(exp, name):
    d = os.path.join(ROOT, "results", exp); os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def climatology():
    """Built once and cached in results/."""
    path = out("", "climatology_l96.npy")
    if not os.path.exists(path):
        print("building the Lorenz-96 climatology (once)...", flush=True)
        np.save(path, l96.climatology(n_snapshots=2000, seed=0))
    return np.load(path)


def run_pool(fn, tasks):
    """Results in task order, with a progress line every tenth of the way."""
    res = []; step = max(1, len(tasks) // 10)
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for i, r in enumerate(ex.map(fn, tasks), 1):
            res.append(r)
            if i % step == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)
    return res
