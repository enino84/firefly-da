"""Twin experiments on Lorenz-96: a single analysis from a climatological ensemble, and a cycled filter."""
import time
import numpy as np
from . import lorenz96 as l96
from .analysis import analyze
from .cost import localization


def setup(S, op, n_obs_every=2, radius=4.0, noise_frac=0.2):
    """Observation network (every n_obs_every-th variable), noise level and localization weights.
    sigma is noise_frac times the climatological standard deviation of the observed quantity."""
    n = S.shape[1]; obs_idx = np.arange(0, n, n_obs_every)
    return dict(obs_idx=obs_idx, sigma=noise_frac * op.f(S).std(), rho=localization(n, obs_idx, radius))


def draw(S, N, rng):
    """A truth and an N-member ensemble, all different states of the climatology."""
    ii = rng.choice(len(S), N + 1, replace=False)
    return S[ii[0]].copy(), S[ii[1:]].copy()


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def one_shot(S, op, method, seed, N=20, **kw):
    """One analysis from a climatological ensemble. The seed fixes truth, ensemble and noise, so
    every method sees the same problem; the optimizer has its own stream."""
    cfg = setup(S, op, **{k: kw.pop(k) for k in ("n_obs_every", "radius", "noise_frac") if k in kw})
    rng = np.random.default_rng(seed); xt, E = draw(S, N, rng)
    y = op.f(xt[cfg["obs_idx"]]) + cfg["sigma"] * rng.standard_normal(cfg["obs_idx"].size)
    t = time.perf_counter()
    Ea, info = analyze(E, y, op=op, method=method, rng=np.random.default_rng(10_000 + seed), **cfg, **kw)
    return dict(rmse_b=rmse(E.mean(0), xt), rmse_a=rmse(Ea.mean(0), xt), spread_a=float(Ea.std(0, ddof=1).mean()),
                J=info["J"], evals=info["evals"], seconds=time.perf_counter() - t,
                data=dict(truth=xt, obs=y, Eb=E, Ea=Ea, w=info["w"]))


def cycle(S, op, method, seed, N=20, n_cycles=300, window_steps=5, inflation=1.05, start_spread=None, store=False, **kw):
    """Forecast window_steps (of 0.01), observe, analyze. The ensemble starts from the climatology
    (the filter has to find the truth), or, with start_spread, from the truth plus white noise of
    that standard deviation (the filter only has to keep it).

    Returns, per cycle: analysis RMSE and spread, mean local cost at the minimizer and cost
    evaluations. With store=True also the whole record in float32: truth (c, n), obs (c, p),
    forecast ensemble before inflation Eb and analysis ensemble Ea (c, N, n). A run that leaves
    the attractor is cut short and its remaining cycles are NaN."""
    cfg = setup(S, op, **{k: kw.pop(k) for k in ("n_obs_every", "radius", "noise_frac") if k in kw})
    rng = np.random.default_rng(seed); orng = np.random.default_rng(10_000 + seed)
    xt, E = draw(S, N, rng)
    if start_spread is not None:
        E = xt + start_spread * rng.standard_normal(E.shape)
    n = xt.size; p = cfg["obs_idx"].size
    out = {k: np.full(n_cycles, np.nan) for k in ("rmse", "spread", "J", "evals")}
    if store:
        out.update(truth=np.full((n_cycles, n), np.nan, np.float32), obs=np.full((n_cycles, p), np.nan, np.float32),
                   Eb=np.full((n_cycles, N, n), np.nan, np.float32), Ea=np.full((n_cycles, N, n), np.nan, np.float32))
    t = time.perf_counter()
    for c in range(n_cycles):
        xt = l96.propagate(xt, window_steps); E = l96.propagate(E, window_steps)
        if not np.isfinite(E).all() or np.abs(E).max() > 1e3:
            break
        y = op.f(xt[cfg["obs_idx"]]) + cfg["sigma"] * rng.standard_normal(p)
        if store:
            out["truth"][c], out["obs"][c], out["Eb"][c] = xt, y, E
        m = E.mean(0); E = m + inflation * (E - m)
        E, info = analyze(E, y, op=op, method=method, rng=orng, **cfg, **kw)
        out["rmse"][c] = rmse(E.mean(0), xt); out["spread"][c] = E.std(0, ddof=1).mean()
        out["J"][c] = info["J"].mean(); out["evals"][c] = info["evals"]
        if store:
            out["Ea"][c] = E
    out.update(seconds=time.perf_counter() - t, obs_idx=cfg["obs_idx"], sigma=cfg["sigma"])
    return out
