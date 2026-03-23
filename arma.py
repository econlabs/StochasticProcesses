"""
General ARMA(p, q) process generator and convenience wrappers.

The ARMA(p, q) model is:

    X_t = c + phi_1 * X_{t-1} + ... + phi_p * X_{t-p}
              + epsilon_t
              + theta_1 * epsilon_{t-1} + ... + theta_q * epsilon_{t-q}

AR(1), AR(2), MA(1), and ARMA(1,1) are all special cases of this
general formulation.  The convenience functions at the bottom of this
module map the individual slider parameters onto the general function.
"""

import numpy as np


def generate(
    n_steps: int,
    n_processes: int,
    *,
    phi: tuple[float, ...] = (),
    theta: tuple[float, ...] = (),
    constant: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """Simulate sample paths of a general ARMA(p, q) process.

    Parameters
    ----------
    n_steps : int
        Length of each sample path (number of time steps).
    n_processes : int
        Number of independent sample paths to generate.
    phi : tuple of float
        AR coefficients (phi_1, ..., phi_p).  Empty tuple means no AR part.
    theta : tuple of float
        MA coefficients (theta_1, ..., theta_q).  Empty tuple means no MA part.
    constant : float
        Constant / intercept term c in the ARMA equation.
    sigma : float
        Standard deviation of the white-noise innovations.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (n_steps, n_processes)
    """
    random_generator = np.random.default_rng(seed)

    ar_order = len(phi)
    ma_order = len(theta)

    # Draw all innovation terms at once: epsilon_t ~ N(0, sigma^2)
    innovations = sigma * random_generator.standard_normal((n_steps, n_processes))

    # Pre-allocate the output array (all zeros)
    data = np.zeros((n_steps, n_processes))

    # We can only start computing once we have enough past values
    start_index = max(ar_order, ma_order)

    for time in range(start_index, n_steps):
        # Start with the constant and the current innovation
        current_value = constant + innovations[time]

        # Add AR contributions: phi_1 * X_{t-1} + phi_2 * X_{t-2} + ...
        for lag in range(ar_order):
            current_value += phi[lag] * data[time - 1 - lag]

        # Add MA contributions: theta_1 * epsilon_{t-1} + theta_2 * epsilon_{t-2} + ...
        for lag in range(ma_order):
            current_value += theta[lag] * innovations[time - 1 - lag]

        data[time] = current_value

    return data


# ---------------------------------------------------------------------------
# Convenience wrappers — one per model shown in the Streamlit UI.
# Each translates the scalar slider parameters into the general
# phi / theta tuple notation.
# ---------------------------------------------------------------------------


def generate_ar1(
    n_steps: int,
    n_processes: int,
    *,
    phi: float = 0.9,
    c: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """AR(1): X_t = c + phi * X_{t-1} + epsilon_t"""
    return generate(n_steps, n_processes, phi=(phi,), constant=c, sigma=sigma, seed=seed)


def generate_ar2(
    n_steps: int,
    n_processes: int,
    *,
    phi1: float = 0.5,
    phi2: float = -0.25,
    c: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """AR(2): X_t = c + phi_1 * X_{t-1} + phi_2 * X_{t-2} + epsilon_t"""
    return generate(n_steps, n_processes, phi=(phi1, phi2), constant=c, sigma=sigma, seed=seed)


def generate_ma1(
    n_steps: int,
    n_processes: int,
    *,
    theta: float = 0.6,
    mu: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """MA(1): X_t = mu + epsilon_t + theta * epsilon_{t-1}"""
    return generate(n_steps, n_processes, theta=(theta,), constant=mu, sigma=sigma, seed=seed)


def generate_arma11(
    n_steps: int,
    n_processes: int,
    *,
    phi: float = 0.7,
    theta: float = 0.4,
    c: float = 0.0,
    sigma: float = 1.0,
    seed=None,
) -> np.ndarray:
    """ARMA(1,1): X_t = c + phi * X_{t-1} + epsilon_t + theta * epsilon_{t-1}"""
    return generate(n_steps, n_processes, phi=(phi,), theta=(theta,), constant=c, sigma=sigma, seed=seed)
