"""EXP-00. Settings of the two hybrids against multi-start Gauss-Newton, on the one-shot problem
of EXP-01 with seeds 1000-1007, which no other experiment uses. Prints the mean cost and the cost
evaluations for quad and sin, best first by the cost on sin. The defaults in fireflyda/analysis.py
were read off this table.
"""
import itertools
import numpy as np
from common import QUICK, out, climatology, run_pool, operators
from fireflyda import cycling

SEEDS = range(1000, 1002 if QUICK else 1008)
KW = dict(N=20, n_obs_every=1, radius=2.0, noise_frac=0.2)
CFGS = [("msgn", dict(ms_starts=s)) for s in (8, 15)]
for pop, it, top, g, a in itertools.product((15, 20), (3, 8), (3, 8, 15), (0.025, 0.25, 1.0), (0.3, 1.0)):
    if not QUICK or (pop, a) == (20, 0.3):
        CFGS.append(("fagn", dict(pop=pop, hybrid_iters=it, hybrid_top=top, fa_gamma=g, fa_alpha=a)))
for pop, it, g, a in itertools.product((10, 15, 20), (4, 6, 10), (0.025, 0.25, 1.0), (0.1, 0.3, 1.0)):
    if not QUICK or (pop, a) == (20, 0.1):
        CFGS.append(("fanewton", dict(fn_pop=pop, fn_iters=it, fn_gamma=g, fn_alpha=a)))
S = None


def task(c):
    global S
    S = climatology() if S is None else S
    method, params = c; row = dict(method=method, **params)
    for name in ("quad", "sin"):
        r = [cycling.one_shot(S, operators.make(name), method, s, **KW, **params) for s in SEEDS]
        row[f"J_{name}"] = np.mean([x["J"].mean() for x in r]); row[f"evals_{name}"] = np.mean([x["evals"] for x in r])
    return row


if __name__ == "__main__":
    import pandas as pd
    climatology()
    print(f"EXP-00: {len(CFGS)} configurations", flush=True)
    df = pd.DataFrame(run_pool(task, CFGS)).sort_values("J_sin")
    df.to_csv(out("EXP-00", "tuning.csv"), index=False)
    cols = ["method", "J_quad", "evals_quad", "J_sin", "evals_sin"]
    print(df[cols + [c for c in df.columns if c not in cols]].head(30).round(3).to_string(index=False))
