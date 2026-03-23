"""
Random Walk with Drift process generator.

Like a standard random walk but with a deterministic trend component:

    X_t = X_{t-1} + mu + sigma * Z_t

The drift parameter mu controls the direction of the trend.
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    mu: float = 0.05,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a random walk with drift.

    Parameters
    ----------
    n_steps : int
        Length of each sample path (number of time steps).
    n_processes : int
        Number of independent sample paths to generate.
    mu : float
        Drift per time step (deterministic trend).
    sigma : float
        Standard deviation of the random component.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    # Each increment has a fixed drift plus a random component
    increments = mu + sigma * random_generator.standard_normal((n_steps, n_processes))

    # The path is the running cumulative sum of these increments
    return np.cumsum(increments, axis=0)
