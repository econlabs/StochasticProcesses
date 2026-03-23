"""
Random Walk process generator.

A random walk is the cumulative sum of white noise increments:

    X_t = X_{t-1} + sigma * Z_t

The process is non-stationary — its variance grows linearly with time.
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a random walk.

    Parameters
    ----------
    n_steps : int
        Length of each sample path (number of time steps).
    n_processes : int
        Number of independent sample paths to generate.
    sigma : float
        Standard deviation of each step.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    # Draw independent increments: each step is sigma * Z_t
    increments = sigma * random_generator.standard_normal((n_steps, n_processes))

    # The random walk is the running cumulative sum of increments
    return np.cumsum(increments, axis=0)
