"""EXP-01. One analysis from a climatological ensemble, every variable observed.

The ensemble spread is the climatological one, so the cost of the multimodal operators has
several basins inside the prior. The question is the optimization alone: which methods reach
the lowest cost, in how many local domains, and at what price in cost evaluations.

Writes to results/EXP-01/:
    oneshot.csv        one row per operator, seed and method
    oneshot_data.npz   everything behind each row, in the same order: truth (r, n), obs (r, p),
                       background ensemble Eb and analysis ensemble Ea (r, N, n), minimizer w
                       (r, n, N) and local cost J (r, n), plus operator, seed and method labels
"""
import numpy as np, pandas as pd
from common import QUICK, OPS, METHODS, out, climatology, run_pool, operators
from fireflyda import cycling

SEEDS = range(5 if QUICK else 50)
S = None


def task(a):
    global S
    S = climatology() if S is None else S
    name, seed, method = a
    r = cycling.one_shot(S, operators.make(name), method, seed, N=20, n_obs_every=1, radius=2.0, noise_frac=0.2)
    return dict(operator=name, seed=seed, method=method, **r)


if __name__ == "__main__":
    climatology()
    tasks = [(o, s, m) for o in OPS for s in SEEDS for m in METHODS]
    print(f"EXP-01: {len(tasks)} analyses", flush=True)
    rows = run_pool(task, tasks)
    data = [r.pop("data") for r in rows]
    df = pd.DataFrame(rows)
    # A domain counts as suboptimal for a method when its cost is more than 5% (plus 0.05)
    # above the lowest cost any method found for that same domain.
    Jall = np.stack(df.pop("J").to_numpy())
    df["J_mean"] = Jall.mean(1); df["suboptimal"] = np.nan
    for _, idx in df.groupby(["operator", "seed"]).indices.items():
        best = Jall[idx].min(0)
        df.loc[df.index[idx], "suboptimal"] = (Jall[idx] > 1.05 * best + 0.05).mean(1)
    df.to_csv(out("EXP-01", "oneshot.csv"), index=False)
    np.savez_compressed(out("EXP-01", "oneshot_data.npz"), J=Jall.astype(np.float32),
                        operator=df.operator.to_numpy().astype(str), seed=df.seed.to_numpy(), method=df.method.to_numpy().astype(str),
                        **{k: np.stack([d[k] for d in data]).astype(np.float32) for k in ("truth", "obs", "Eb", "Ea", "w")})
    print(df.groupby(["operator", "method"], sort=False)[["rmse_b", "rmse_a", "J_mean", "suboptimal", "evals", "seconds"]].mean().round(3).to_string())
