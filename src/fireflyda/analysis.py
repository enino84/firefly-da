"""One analysis step. Every method does the same thing with a different minimizer: find w* in
each local domain, then build the analysis ensemble with the ETKF transform linearized at w*.

    letkf   no minimization: the ensemble's own statistical linearization (Hunt et al., 2007)
    gn      Gauss-Newton from the background (the iterative / maximum-likelihood ensemble filter)
    msgn    Gauss-Newton from the background and from random draws of the prior, keep the best
    fa      firefly alone
    fagn    firefly, then Gauss-Newton from its best candidates (sequential hybrid)
    fanewton  the Gauss-Newton step inside the firefly move (embedded hybrid)
    de      differential evolution alone
    degn    differential evolution, then Gauss-Newton from its best candidates
"""
import numpy as np
from .cost import LocalCost
from . import optimizers as opt

METHODS = ["letkf", "gn", "msgn", "fa", "fagn", "fanewton", "de", "degn"]

# The hybrid settings come from experiments/exp00_tuning.py (seeds 1000-1007, which no other
# experiment uses). With them msgn, fagn and degn spend a similar number of cost evaluations.
DEFAULTS = dict(
    gn_iters=15,          # Gauss-Newton iterations
    ms_starts=15,         # msgn: number of starts
    pop=20,               # fa, de: population
    iters=30,             # fa, de: sweeps when used alone
    hybrid_iters=3,       # fagn, degn: sweeps before the refinement
    hybrid_top=15,        # fagn, degn: candidates refined with Gauss-Newton
    hybrid_gn_iters=10,
    fn_pop=20,            # fanewton: population
    fn_iters=6,           # fanewton: sweeps (each one a Newton step and a firefly move)
    fn_alpha=0.1, fn_gamma=0.25,
    fa_alpha=0.3, fa_decay=0.95, fa_beta0=1.0, fa_gamma=None,
    de_F=0.6, de_CR=0.9,
)


def analyze(E, y, obs_idx, op, sigma, rho, method="fagn", rng=None, **params):
    """E is the forecast ensemble (N, n). Returns the analysis ensemble and a dict with the mean
    cost at w*, the cost evaluations per local domain and w* itself."""
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng() if rng is None else rng
    N, n = E.shape
    xb = E.mean(0); X = (E - xb).T / np.sqrt(N - 1.0)
    cost = LocalCost(xb, X, y, obs_idx, op, sigma, rho)

    if method == "letkf":
        HE = op.f(E[:, obs_idx]); yb = HE.mean(0); Y = (HE - yb).T / np.sqrt(N - 1.0)       # (p, N)
        cY = cost.c[:, :, None] * Y[None]                                                    # (n, p, N)
        H = np.eye(N) + np.einsum("dpk,pl->dkl", cY, Y)
        w = np.linalg.solve(H, np.einsum("dpk,p->dk", cY, y - yb)[..., None])[..., 0]
        cost.evals += 1
    else:
        fa_kw = dict(alpha=p["fa_alpha"], decay=p["fa_decay"], beta0=p["fa_beta0"], gamma=p["fa_gamma"])
        de_kw = dict(F=p["de_F"], CR=p["de_CR"])
        if method == "gn":
            W, J = opt.gauss_newton(cost, np.zeros((n, 1, N)), p["gn_iters"])
        elif method == "msgn":
            W, J = opt.gauss_newton(cost, opt.starts(n, p["ms_starts"], N, rng), p["gn_iters"])
        elif method == "fanewton":
            W, J = opt.firefly_newton(cost, opt.starts(n, p["fn_pop"], N, rng), rng, p["fn_iters"], alpha=p["fn_alpha"],
                                      decay=p["fa_decay"], beta0=p["fa_beta0"], gamma=p["fn_gamma"])
        elif method in ("fa", "fagn", "de", "degn"):
            W0 = opt.starts(n, p["pop"], N, rng)
            it = p["iters"] if method in ("fa", "de") else p["hybrid_iters"]
            W, J = opt.firefly(cost, W0, rng, it, **fa_kw) if method.startswith("fa") else opt.differential_evolution(cost, W0, rng, it, **de_kw)
            if method.endswith("gn"):
                Wk, _ = opt.best_of(W, J, p["hybrid_top"])
                W, J = opt.gauss_newton(cost, Wk, p["hybrid_gn_iters"])
        else:
            raise ValueError(f"unknown method {method!r}")
        w = opt.best_of(W, J, 1)[0][:, 0, :]
        _, H = cost.linearize(w[:, None, :]); H = H[:, 0]; cost.evals -= 1

    lam, V = np.linalg.eigh(H)
    T = (V / np.sqrt(lam)[:, None, :]) @ np.swapaxes(V, 1, 2)                                # H^(-1/2), (n, N, N)
    Wa = w[:, :, None] + np.sqrt(N - 1.0) * T
    Ea = xb[None, :] + np.einsum("dk,dkj->jd", X, Wa)
    Jw = LocalCost(xb, X, y, obs_idx, op, sigma, rho).J(w[:, None, :])[:, 0]
    return Ea, dict(J=Jw, evals=cost.evals, w=w)
