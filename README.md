# firefly-da

The firefly algorithm as the global search of an ensemble analysis with a **nonlinear observation
operator**, with Gauss-Newton as the local refinement. Step E0 of the project: everything on
Lorenz-96, to find out whether there is an effect before moving to `swesphere`.

## The problem

In ensemble space, x = mean + X w with X the scaled anomalies, the local analysis minimizes

    J(w) = 1/2 |w|^2 + 1/2 sum_j rho_j (y_j - H_j(mean + X w))^2 / sigma^2

With a nonlinear H this is no longer quadratic and can have several minima. Gauss-Newton
linearizes H at the current iterate and lands in the minimum nearest to where it starts. The
firefly algorithm moves a population through w-space: firefly i moves toward every brighter j,

    w_i <- w_i + beta0 exp(-gamma r_ij^2) (w_j - w_i) + alpha eps

Two hybrids. The sequential one (`fagn`) runs the firefly sweeps and then refines the best
candidates with Gauss-Newton. The embedded one (`fanewton`) puts Newton inside the move: in every
sweep each firefly first takes its own Gauss-Newton step, with H linearized at that firefly,

    w_i <- w_i + t s_i                                       s_i the Gauss-Newton step at w_i
    w_i <- w_i + beta0 exp(-gamma r_ij^2) (w_j - w_i) + alpha eps     for every brighter j

so Newton gives the descent direction, the attraction carries information between basins and the
noise explores. Every method ends the same way: the ETKF transform linearized at the minimizer it
found.

## Operators (`fireflyda.operators`)

| name | H(x) | effect on the cost |
|---|---|---|
| `linear` | x | quadratic, the reference |
| `power3`, `power5`, `power7`, `power9` | c (x/c) \|x/c\|^(g-1) with g = 3, 5, 7, 9 | monotone, but the derivative vanishes at zero and Gauss-Newton can stall there |
| `quad` | x^2 | sign ambiguity, two basins per observation |
| `abs` | \|x\| | two basins, no derivative at zero |
| `sin` | sin(k x) | periodic, many basins |
| `tanh` | tanh(x/s) | saturation, flat cost |

## Methods (`fireflyda.analysis`)

| name | what it is |
|---|---|
| `letkf` | no minimization, the ensemble's statistical linearization |
| `gn` | Gauss-Newton from the background (iterative ensemble filter) |
| `msgn` | Gauss-Newton from 15 starts, keep the best: **the baseline to beat at equal budget** |
| `fa` | firefly alone |
| `fagn` | firefly, then Gauss-Newton (sequential hybrid) |
| `fanewton` | Gauss-Newton step inside the firefly move (embedded hybrid) |
| `de`, `degn` | differential evolution, alone and with Gauss-Newton: another metaheuristic, same budget |

## Run

    pip install -e ".[test]"
    python -m pytest -q
    QUICK=1 bash experiments/run_all.sh     # a few minutes, checks everything
    bash experiments/run_all.sh             # full

`WORKERS`, `OPS` and `METHODS` are read from the environment (see `experiments/common.py`).

| experiment | question | output |
|---|---|---|
| `exp00_tuning.py` | which hybrid settings, on seeds no other experiment uses | `results/EXP-00/tuning.csv` |
| `exp01_oneshot.py` | one analysis from a climatological ensemble: who reaches the lowest cost, at what price | `results/EXP-01/oneshot.csv`, `oneshot_data.npz` |
| `exp02_cycling.py` | cycled filter, 6 h and 24 h windows; `START_SPREAD=0.5` starts near the truth | `results/EXP-02/cycling*.csv`, `runs/*.npz` |

## What is saved

Everything needed to redo any statistic or figure without running again.

- `EXP-01/oneshot_data.npz`: for every row of the csv, in the same order, the truth, the
  observations, the background and analysis ensembles, the minimizer `w` of every local domain
  and its cost `J`.
- `EXP-02/runs/<tag>_<operator>_w<window>_s<seed>_<method>.npz`: one file per run (about 2 MB,
  float32) with, per cycle, the truth, the observations, the forecast ensemble before inflation
  `Eb`, the analysis ensemble `Ea`, and the series `rmse`, `spread`, `J` and `evals`. The csv has
  the file name of each run in the column `record`. `SAVE_ENS=0` keeps only the series.

```python
import numpy as np
r = np.load("results/EXP-02/runs/cycling_quad_w5_s0_fanewton.npz")
rmse = np.sqrt(((r["Ea"].mean(1) - r["truth"]) ** 2).mean(1))      # same as r["rmse"]
spread = r["Ea"].std(1, ddof=1).mean(1)
```

## References

- X.-S. Yang (2009). Firefly algorithms for multimodal optimization. In *Stochastic Algorithms:
  Foundations and Applications (SAGA 2009)*, LNCS 5792, 169-178. Springer.
- X.-S. Yang (2008). *Nature-Inspired Metaheuristic Algorithms*. Luniver Press.
- B. R. Hunt, E. J. Kostelich, I. Szunyogh (2007). Efficient data assimilation for spatiotemporal
  chaos: a local ensemble transform Kalman filter. *Physica D* 230, 112-126.
- M. Zupanski (2005). Maximum likelihood ensemble filter: theoretical aspects. *Monthly Weather
  Review* 133, 1710-1726.
- R. Storn, K. Price (1997). Differential evolution. *Journal of Global Optimization* 11, 341-359.
- E. N. Lorenz (1996). Predictability: a problem partly solved. *Proc. ECMWF Seminar on
  Predictability*.
