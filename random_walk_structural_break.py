"""
Random Walk with Structural Break generator.

This process models a regime switch: the drift and volatility change
at a specified break point.  Before the break the increments follow
N(mu_before, sigma_before^2), after the break N(mu_after, sigma_after^2).
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    mu_before: float = 0.0,
    mu_after: float = 0.5,
    sigma_before: float = 1.0,
    sigma_after: float = 2.0,
    break_point: float = 0.5,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a random walk with a structural break.

    Parameters
    ----------
    n_steps : int
        Total length of each sample path.
    n_processes : int
        Number of independent sample paths to generate.
    mu_before : float
        Drift per step in the first regime (before the break).
    mu_after : float
        Drift per step in the second regime (after the break).
    sigma_before : float
        Volatility in the first regime.
    sigma_after : float
        Volatility in the second regime.
    break_point : float
        Fraction of the time series where the regime switch occurs (0 to 1).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    # Determine the index where the regime switches
    break_index = int(n_steps * break_point)

    # Generate increments for the first regime (before the break)
    increments_before = (
        mu_before
        + sigma_before * random_generator.standard_normal((break_index, n_processes))
    )

    # Generate increments for the second regime (after the break)
    steps_after = n_steps - break_index
    increments_after = (
        mu_after
        + sigma_after * random_generator.standard_normal((steps_after, n_processes))
    )

    # Concatenate both regimes into one sequence of increments
    all_increments = np.vstack([increments_before, increments_after])

    # The path is the running cumulative sum
    return np.cumsum(all_increments, axis=0)
