"""EXP-02. Cycled filter, every other variable observed.

By default the ensemble starts from the climatology, so the filter has to find the truth. With
START_SPREAD=0.5 it starts from the truth plus noise of that size and only has to keep it; the
outputs then carry the tag cycling_near instead of cycling.

Two regimes: a 6 h window (window_steps = 5), where a filter that has locked on keeps a small
spread and the cost is close to quadratic, and a 24 h window (20), where the forecast spread is
larger. Each run reports the analysis RMSE averaged after the burn-in and whether it locked on
(final-quarter RMSE below half the climatological standard deviation).

Writes to results/EXP-02/:
    cycling.csv            one row per run, with the name of its record
    runs/cycling_<operator>_w<window>_s<seed>_<method>.npz
                           the whole run, float32, per cycle c: truth (c, n), obs (c, p), forecast
                           ensemble before inflation Eb and analysis ensemble Ea (c, N, n), and the
                           series rmse, spread, J (mean local cost at the minimizer) and evals;
                           plus obs_idx, sigma, inflation and window_steps
About 2 MB per run. SAVE_ENS=0 keeps only the series.
"""
import os
import numpy as np, pandas as pd
from common import QUICK, OPS, METHODS, out, climatology, run_pool, operators
from fireflyda import cycling

SEEDS = range(2 if QUICK else 10)
N_CYCLES = 60 if QUICK else 300
BURN = N_CYCLES // 3
WINDOWS = [5, 20]
INFLATION = 1.05
START = float(os.environ["START_SPREAD"]) if os.environ.get("START_SPREAD") else None
TAG = "cycling" if START is None else "cycling_near"
SAVE_ENS = os.environ.get("SAVE_ENS", "1") == "1"
S = None


def task(a):
    global S
    S = climatology() if S is None else S
    name, window, seed, method = a
    r = cycling.cycle(S, operators.make(name), method, seed, N=20, n_cycles=N_CYCLES, window_steps=window, inflation=INFLATION,
                      start_spread=START, store=SAVE_ENS, n_obs_every=2, radius=4.0, noise_frac=0.2)
    e = r["rmse"]; ok = bool(np.isfinite(e).all()); seconds = r.pop("seconds")
    record = f"{TAG}_{name}_w{window}_s{seed}_{method}.npz"
    os.makedirs(out("EXP-02", "runs"), exist_ok=True)
    np.savez_compressed(os.path.join(out("EXP-02", "runs"), record), inflation=INFLATION, window_steps=window,
                        **{k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype == np.float64 else v) for k, v in r.items()})
    return dict(operator=name, window=window, seed=seed, method=method, completed=ok,
                rmse=float(np.mean(e[BURN:])) if ok else np.nan,
                locked=bool(ok and np.mean(e[-N_CYCLES // 4:]) < 0.5 * S.std()),
                spread=float(np.mean(r["spread"][BURN:])) if ok else np.nan,
                evals=float(np.nanmean(r["evals"])), seconds=seconds, record=record)


if __name__ == "__main__":
    climatology()
    tasks = [(o, w, s, m) for o in OPS for w in WINDOWS for s in SEEDS for m in METHODS]
    print(f"EXP-02: {len(tasks)} runs of {N_CYCLES} cycles", flush=True)
    df = pd.DataFrame(run_pool(task, tasks)); df.to_csv(out("EXP-02", TAG + ".csv"), index=False)
    g = df.groupby(["operator", "window", "method"], sort=False)
    t = g[["rmse", "spread", "evals", "seconds"]].mean().round(3); t.insert(0, "locked", g["locked"].sum().astype(str) + f"/{len(SEEDS)}")
    print(t.to_string())
