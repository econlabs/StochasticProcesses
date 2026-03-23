"""
Central configuration for the Stochastic Processes Explorer.

All default values, slider ranges, process descriptions, and the
neon colour palette are defined here.  The Streamlit app reads this
file to build the UI dynamically — no parameter is hard-coded
in the frontend.
"""

DEFAULTS = {
    "n_steps": 500,
    "n_processes": 1,
    "max_lags": 40,
}

NEON_COLORS = [
    "#00FFFF",  # cyan
    "#FF00FF",  # magenta
    "#39FF14",  # neon green
    "#FFD700",  # gold
    "#FF6B6B",  # coral
    "#00FF7F",  # spring green
    "#FF1493",  # deep pink
    "#7B68EE",  # slate blue
    "#FF4500",  # orange red
    "#1E90FF",  # dodger blue
]

PROCESS_CONFIG = {
    # ----- basic processes -----
    "White Noise": {
        "module": "white_noise",
        "category": "Basic Processes",
        "description": "i.i.d. random variables — no memory, no structure.",
        "params": {
            "mu": {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.1, "label": "μ  Mean"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Std Dev"},
        },
    },
    "Random Walk": {
        "module": "random_walk",
        "category": "Basic Processes",
        "description": "Cumulative sum of white noise — non-stationary, variance grows linearly.",
        "params": {
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Step Size"},
        },
    },
    "Random Walk with Drift": {
        "module": "random_walk_drift",
        "category": "Basic Processes",
        "description": "Random walk with a deterministic trend — drift controls the direction.",
        "params": {
            "mu": {"default": 0.05, "min": -1.0, "max": 1.0, "step": 0.01, "label": "μ  Drift"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Step Size"},
        },
    },
    # ----- stationary linear models -----
    "AR(1)": {
        "module": "arma",
        "category": "Stationary Linear Models",
        "description": "First-order autoregression — |φ|<1 is stationary with mean reversion, φ=1 is a unit root.",
        "params": {
            "phi": {"default": 0.9, "min": -1.0, "max": 1.0, "step": 0.01, "label": "φ  AR Coefficient"},
            "c": {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.1, "label": "c  Constant"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Innovation Std Dev"},
        },
    },
    "AR(2)": {
        "module": "arma",
        "category": "Stationary Linear Models",
        "description": "Second-order autoregression — can produce quasi-cycles and oscillations.",
        "params": {
            "phi1": {"default": 0.5, "min": -2.0, "max": 2.0, "step": 0.01, "label": "φ₁  AR(1) Coefficient"},
            "phi2": {"default": -0.25, "min": -1.0, "max": 1.0, "step": 0.01, "label": "φ₂  AR(2) Coefficient"},
            "c": {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.1, "label": "c  Constant"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Innovation Std Dev"},
        },
    },
    "MA(1)": {
        "module": "arma",
        "category": "Stationary Linear Models",
        "description": "First-order moving average — finite memory, ACF cuts off after lag 1.",
        "params": {
            "theta": {"default": 0.6, "min": -2.0, "max": 2.0, "step": 0.01, "label": "θ  MA Coefficient"},
            "mu": {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.1, "label": "μ  Mean"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Innovation Std Dev"},
        },
    },
    "ARMA(1,1)": {
        "module": "arma",
        "category": "Stationary Linear Models",
        "description": "Combination of AR(1) and MA(1) — shows how both components interact.",
        "params": {
            "phi": {"default": 0.7, "min": -1.0, "max": 1.0, "step": 0.01, "label": "φ  AR Coefficient"},
            "theta": {"default": 0.4, "min": -2.0, "max": 2.0, "step": 0.01, "label": "θ  MA Coefficient"},
            "c": {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.1, "label": "c  Constant"},
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Innovation Std Dev"},
        },
    },
    # ----- non-stationary processes -----
    "Brownian Motion": {
        "module": "brownian_motion",
        "category": "Non-Stationary Processes",
        "description": "Wiener process — continuous-time analogue of a random walk.",
        "params": {
            "sigma": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ  Volatility"},
            "dt": {"default": 0.01, "min": 0.001, "max": 0.1, "step": 0.001, "label": "Δt  Time Step", "format": "%.3f"},
        },
    },
    "Geometric Brownian Motion": {
        "module": "geometric_brownian_motion",
        "category": "Non-Stationary Processes",
        "description": "Black-Scholes core — multiplicative model for stock prices.",
        "params": {
            "mu": {"default": 0.05, "min": -1.0, "max": 1.0, "step": 0.01, "label": "μ  Drift (annualised)"},
            "sigma": {"default": 0.2, "min": 0.01, "max": 2.0, "step": 0.01, "label": "σ  Volatility"},
            "S0": {"default": 100.0, "min": 1.0, "max": 1000.0, "step": 1.0, "label": "S₀  Start Price"},
            "dt": {"default": 0.01, "min": 0.001, "max": 0.1, "step": 0.001, "label": "Δt  Time Step", "format": "%.3f"},
        },
    },
    "Random Walk with Structural Break": {
        "module": "random_walk_structural_break",
        "category": "Non-Stationary Processes",
        "description": "Regime switch — drift and variance change at the break point.",
        "params": {
            "mu_before": {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.01, "label": "μ₁  Drift Before Break"},
            "mu_after": {"default": 0.5, "min": -2.0, "max": 2.0, "step": 0.01, "label": "μ₂  Drift After Break"},
            "sigma_before": {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ₁  Volatility Before Break"},
            "sigma_after": {"default": 2.0, "min": 0.1, "max": 5.0, "step": 0.1, "label": "σ₂  Volatility After Break"},
            "break_point": {"default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05, "label": "Break Point (fraction)"},
        },
    },
}
