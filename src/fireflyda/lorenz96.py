"""Lorenz-96 (Lorenz, 1996). The state is the last axis, so an ensemble (N, n) steps at once."""
import numpy as np


def rhs(x, F=8.0):
    return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + F


def propagate(x, n_steps, dt=0.01, F=8.0):
    """RK4, n_steps of size dt. One time unit is about five days; 0.05 is the usual 6 h."""
    x = np.array(x, dtype=float)
    for _ in range(int(n_steps)):
        k1 = rhs(x, F); k2 = rhs(x + 0.5 * dt * k1, F); k3 = rhs(x + 0.5 * dt * k2, F); k4 = rhs(x + dt * k3, F)
        x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return x


def climatology(n=40, n_snapshots=2000, every_steps=50, spinup_steps=5000, seed=0, F=8.0):
    """Snapshots of one long run, every_steps apart (50 steps = 0.5 time units, decorrelated)."""
    rng = np.random.default_rng(seed)
    x = propagate(F + rng.standard_normal(n), spinup_steps, F=F)
    S = np.empty((n_snapshots, n))
    for i in range(n_snapshots):
        x = propagate(x, every_steps, F=F); S[i] = x
    return S
