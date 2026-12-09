"""The local analysis cost in ensemble space, for all the local domains at once.

With scaled anomalies X = (E - mean) / sqrt(N - 1), a state is x = mean + X w and the prior on w
is N(0, I). For the domain of grid point d, with localization weights rho[d, j] on observation j,

    J_d(w) = 1/2 |w|^2 + 1/2 sum_j rho[d, j] (y_j - f(x_j(w)))^2 / sigma^2

W has shape (n, m, N): n local domains, m candidates per domain, N ensemble members.
"""
import numpy as np


def gaspari_cohn(r):
    """Gaspari and Cohn (1999) fifth-order function; r is distance over the half-width, zero at r >= 2."""
    r = np.abs(np.asarray(r, dtype=float)); out = np.zeros_like(r)
    a = r <= 1.0; b = (r > 1.0) & (r < 2.0)
    ra, rb = r[a], r[b]
    out[a] = -0.25 * ra ** 5 + 0.5 * ra ** 4 + 0.625 * ra ** 3 - 5.0 / 3.0 * ra ** 2 + 1.0
    out[b] = rb ** 5 / 12.0 - 0.5 * rb ** 4 + 0.625 * rb ** 3 + 5.0 / 3.0 * rb ** 2 - 5.0 * rb + 4.0 - 2.0 / (3.0 * rb)
    return out


def localization(n, obs_idx, radius):
    """rho[d, j] on a periodic line of n points: Gaspari-Cohn of the distance from d to observation j."""
    d = np.abs(np.arange(n)[:, None] - np.asarray(obs_idx)[None, :]); d = np.minimum(d, n - d)
    return gaspari_cohn(d / float(radius))


class LocalCost:
    def __init__(self, xb, X, y, obs_idx, op, sigma, rho):
        self.n, self.N = X.shape
        self.xo, self.Xo, self.y, self.op = xb[obs_idx], X[obs_idx], y, op
        self.c = rho / sigma ** 2                      # (n, p)
        self.evals = 0.0                               # cost evaluations per local domain, running total

    def J(self, W, count=None):
        res = self.y - self.op.f(self.xo + W @ self.Xo.T)                    # (n, m, p)
        self.evals += W.shape[1] if count is None else count
        return 0.5 * (W ** 2).sum(-1) + 0.5 * (self.c[:, None, :] * res ** 2).sum(-1)

    def linearize(self, W):
        """Gradient and Gauss-Newton Hessian of J at W, and the linearized Y = diag(f'(x)) Xo."""
        xo = self.xo + W @ self.Xo.T
        res = self.y - self.op.f(xo)
        Y = self.op.df(xo)[..., None] * self.Xo                              # (n, m, p, N)
        cY = self.c[:, None, :, None] * Y
        g = W - np.einsum("dmpk,dmp->dmk", cY, res)
        H = np.eye(self.N) + np.einsum("dmpk,dmpl->dmkl", cY, Y)
        self.evals += W.shape[1]
        return g, H
