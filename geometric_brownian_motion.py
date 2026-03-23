"""
Geometric Brownian Motion (GBM) generator.

GBM is the standard model for stock prices (Black-Scholes framework).
It is a multiplicative process where the *logarithm* of the price
follows a Brownian motion with drift:

    S(t) = S_0 * exp( (mu - 0.5 * sigma^2) * t  +  sigma * W(t) )
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    mu: float = 0.05,
    sigma: float = 0.2,
    S0: float = 100.0,
    dt: float = 0.01,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a Geometric Brownian Motion.

    Parameters
    ----------
    n_steps : int
        Number of discrete time steps to simulate.
    n_processes : int
        Number of independent sample paths to generate.
    mu : float
        Annualised drift (expected return).
    sigma : float
        Annualised volatility.
    S0 : float
        Initial price / starting value.
    dt : float
        Size of each time step (as fraction of a year).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
        Simulated price paths (always positive).
    """
    random_generator = np.random.default_rng(seed)

    # Compute log-returns for each time step using the exact solution.
    # The drift correction -0.5 * sigma^2 comes from Itô's lemma.
    drift_per_step = (mu - 0.5 * sigma ** 2) * dt
    diffusion_per_step = sigma * np.sqrt(dt)
    random_shocks = random_generator.standard_normal((n_steps, n_processes))

    log_returns = drift_per_step + diffusion_per_step * random_shocks

    # Cumulate the log-returns and exponentiate to get price levels
    cumulative_log_returns = np.cumsum(log_returns, axis=0)
    price_paths = S0 * np.exp(cumulative_log_returns)

    return price_paths
