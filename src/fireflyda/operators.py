"""Pointwise observation operators, a ladder of difficulty for the analysis.

Each one gives f(x) and its derivative df(x), elementwise. What each does to the cost:

    linear  x                      quadratic cost, the reference
    power   c (x/c)|x/c|^(g-1)     monotone: nonlinear but one minimum (g is the knob;
                                   'power5' is g = 5, 'power1' is the linear operator)
    quad    x^2                    sign ambiguity: two basins
    abs     |x|                    two basins and no derivative at zero
    sin     sin(k x)               periodic: many basins
    tanh    tanh(x/s)              saturation: flat cost far from zero
"""
import numpy as np


class Pointwise:
    def __init__(self, name, f, df):
        self.name, self.f, self.df = name, f, df

    def __repr__(self):
        return f"Pointwise({self.name})"


def make(name, gamma=3.0, c=3.0, k=1.0, s=3.0):
    if name.startswith("power") and name[5:]:
        gamma = float(name[5:])
    if name == "linear":
        return Pointwise(name, lambda x: x, lambda x: np.ones_like(x))
    if name.startswith("power"):
        return Pointwise(name, lambda x: c * np.sign(x) * np.abs(x / c) ** gamma, lambda x: gamma * np.abs(x / c) ** (gamma - 1.0))
    if name == "quad":
        return Pointwise(name, lambda x: x ** 2, lambda x: 2.0 * x)
    if name == "abs":
        return Pointwise(name, np.abs, np.sign)
    if name == "sin":
        return Pointwise(name, lambda x: np.sin(k * x), lambda x: k * np.cos(k * x))
    if name == "tanh":
        return Pointwise(name, lambda x: np.tanh(x / s), lambda x: (1.0 - np.tanh(x / s) ** 2) / s)
    raise ValueError(f"unknown operator {name!r}")


NAMES = ["linear", "power", "quad", "abs", "sin", "tanh"]
