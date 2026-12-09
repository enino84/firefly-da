"""Minimizers of the local cost. All of them take W0 of shape (n, m, N) and work on every local
domain at once; they return the candidates and their costs, (n, m, N) and (n, m).

firefly follows Yang (2009): firefly i moves toward every brighter firefly j,

    w_i <- w_i + beta0 exp(-gamma r_ij^2) (w_j - w_i) + alpha eps,      alpha <- alpha * decay

Two choices to note. The targets w_j are the positions at the start of the sweep, which lets the
sweep run as array operations. And the brightest firefly stays where it is instead of taking a
random step, so the best cost never gets worse.

firefly_newton puts the Gauss-Newton step inside that move (see its docstring).
"""
import numpy as np


def _newton_step(cost, W, J, active, max_halvings=6):
    """One Gauss-Newton step with step halving for the active candidates, in place: the step is
    taken only if the cost goes down. Returns who moved and by how much the cost fell."""
    g, H = cost.linearize(W)
    s = np.linalg.solve(H, -g[..., None])[..., 0]
    t = np.ones(J.shape); done = ~active; moved = np.zeros(J.shape, dtype=bool); fall = np.zeros(J.shape)
    for _ in range(max_halvings):
        Wt = W + t[..., None] * s
        Jt = cost.J(Wt, count=(~done).sum() / cost.n)
        ok = (~done) & (Jt < J)
        fall[ok] = J[ok] - Jt[ok]; W[ok] = Wt[ok]; J[ok] = Jt[ok]
        moved |= ok; done |= ok; t[~done] *= 0.5
        if done.all():
            break
    return moved, fall


def _attract(cost, W, J, rng, alpha, beta0, gamma):
    """One firefly sweep: every firefly moves toward each brighter one and takes a random step."""
    Wold, Jold = W.copy(), J.copy()
    for j in range(W.shape[1]):
        brighter = Jold[:, j:j + 1] < Jold                                   # (n, m): j outshines i
        diff = Wold[:, j:j + 1, :] - W
        beta = beta0 * np.exp(-gamma * (diff ** 2).sum(-1))
        move = beta[..., None] * diff + alpha * rng.standard_normal(W.shape)
        W = np.where(brighter[..., None], W + move, W)
    return W, cost.J(W)


def gauss_newton(cost, W0, iters=15, max_halvings=6, tol=1e-6):
    """Gauss-Newton with step halving, from every start in W0. A start stops when a step lowers
    its cost by less than tol (relative) or no descent is found."""
    W = W0.copy(); J = cost.J(W)
    active = np.ones(J.shape, dtype=bool)
    for _ in range(iters):
        Jprev = J.copy()
        moved, fall = _newton_step(cost, W, J, active, max_halvings)
        active &= moved & (fall >= tol * (1.0 + Jprev))
        if not active.any():
            break
    return W, J


def firefly(cost, W0, rng, iters=30, alpha=0.3, decay=0.95, beta0=1.0, gamma=None):
    """gamma defaults to 1 / (2 N): distances between draws of N(0, I) in N dimensions are about
    sqrt(2 N), so with gamma = 1 no firefly would see any other."""
    gamma = 1.0 / (2.0 * W0.shape[2]) if gamma is None else gamma
    W = W0.copy(); J = cost.J(W)
    for _ in range(iters):
        W, J = _attract(cost, W, J, rng, alpha, beta0, gamma)
        alpha *= decay
    return W, J


def firefly_newton(cost, W0, rng, iters=6, alpha=0.3, decay=0.95, beta0=1.0, gamma=None, polish=5):
    """Newton inside the firefly move. In every sweep each firefly first takes its own
    Gauss-Newton step (H linearized at that firefly, step halving), then the usual move:

        w_i <- w_i + t s_i                                        s_i the Gauss-Newton step at w_i
        w_i <- w_i + beta0 exp(-gamma r_ij^2) (w_j - w_i) + alpha eps      for every brighter j

    Newton is the descent direction, the attraction carries information between basins and the
    noise explores. The brightest firefly only takes Newton steps, so the best cost never rises.
    At the end the best firefly gets up to `polish` plain Gauss-Newton iterations to converge.
    Returns that one candidate per domain, (n, 1, N)."""
    gamma = 1.0 / (2.0 * W0.shape[2]) if gamma is None else gamma
    W = W0.copy(); J = cost.J(W); everyone = np.ones(J.shape, dtype=bool)
    for _ in range(iters):
        _newton_step(cost, W, J, everyone)
        W, J = _attract(cost, W, J, rng, alpha, beta0, gamma)
        alpha *= decay
    return gauss_newton(cost, best_of(W, J, 1)[0], polish)


def differential_evolution(cost, W0, rng, iters=30, F=0.6, CR=0.9):
    """DE/rand/1/bin (Storn and Price, 1997), the reference metaheuristic at the same budget."""
    n, m, N = W0.shape
    W = W0.copy(); J = cost.J(W)
    for _ in range(iters):
        perm = np.argsort(rng.random((n, m)), axis=1)[..., None]
        a = np.take_along_axis(W, perm, axis=1); b = np.roll(a, 1, axis=1); c = np.roll(a, 2, axis=1)
        cross = rng.random(W.shape) < CR
        cross[np.arange(n)[:, None], np.arange(m)[None, :], rng.integers(N, size=(n, m))] = True
        T = np.where(cross, a + F * (b - c), W)
        Jt = cost.J(T); better = Jt < J
        W[better] = T[better]; J[better] = Jt[better]
    return W, J


def starts(n, m, N, rng, scale=1.0):
    """m starting points per domain: the background (w = 0) and m - 1 draws of the prior N(0, I)."""
    W0 = scale * rng.standard_normal((n, m, N)); W0[:, 0, :] = 0.0
    return W0


def best_of(W, J, k=1):
    """The k best candidates of each domain, best first."""
    idx = np.argsort(J, axis=1)[:, :k]
    return np.take_along_axis(W, idx[..., None], axis=1), np.take_along_axis(J, idx, axis=1)
