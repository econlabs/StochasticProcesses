"""
Brownian Motion (Wiener Process) generator.

Brownian motion is the continuous-time analogue of a random walk.
Each increment is normally distributed with variance sigma^2 * dt:

    W(t + dt) = W(t) + sigma * sqrt(dt) * Z_t
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    sigma: float = 1.0,
    dt: float = 0.01,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a Brownian motion (Wiener process).

    Parameters
    ----------
    n_steps : int
        Number of discrete time steps to simulate.
    n_processes : int
        Number of independent sample paths to generate.
    sigma : float
        Volatility (diffusion coefficient).
    dt : float
        Size of each time step.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    # Each increment is scaled by sigma * sqrt(dt) to match the
    # continuous-time variance: Var[W(t)] = sigma^2 * t
    increments = sigma * np.sqrt(dt) * random_generator.standard_normal((n_steps, n_processes))

    # The Brownian path is the cumulative sum of these increments
    return np.cumsum(increments, axis=0)
