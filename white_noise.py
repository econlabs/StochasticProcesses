"""
White Noise process generator.

White noise is a sequence of independent, identically distributed (i.i.d.)
random variables.  It has no memory and no autocorrelation structure.
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    mu: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a white noise process.

    Parameters
    ----------
    n_steps : int
        Length of each sample path (number of time steps).
    n_processes : int
        Number of independent sample paths to generate.
    mu : float
        Mean of the distribution.
    sigma : float
        Standard deviation of the distribution.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    # Each value is drawn independently: X_t = mu + sigma * Z_t, where Z_t ~ N(0,1)
    noise = random_generator.standard_normal((n_steps, n_processes))
    return mu + sigma * noise
