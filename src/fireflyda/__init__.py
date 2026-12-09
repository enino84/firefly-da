"""fireflyda: the firefly algorithm (Yang, 2009) as the global search of an ensemble
analysis with a nonlinear observation operator, with Gauss-Newton as the local refinement.

    from fireflyda import lorenz96, operators, analysis
"""
from . import lorenz96, operators, cost, optimizers, analysis, cycling

__version__ = "0.2.0"
__all__ = ["lorenz96", "operators", "cost", "optimizers", "analysis", "cycling", "__version__"]
