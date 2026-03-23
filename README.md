# Stochastic Processes Explorer

An interactive Streamlit dashboard for simulating and visualising fundamental stochastic processes.
Select processes, adjust parameters with sliders, and instantly see the generated sample paths alongside their autocorrelation function (ACF).

---

## Technical Guide

### Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

| Library    | Min Version | Purpose                          |
|------------|-------------|----------------------------------|
| numpy      | ≥ 2.0      | Numerical computation            |
| streamlit  | ≥ 1.30     | Web-based interactive UI         |
| plotly     | ≥ 5.18     | Interactive charts                |

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/StochasticProcesses_Examples.git
cd StochasticProcesses_Examples

# Create a virtual environment with uv
uv venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Or on macOS / Linux
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### Usage

```bash
streamlit run streamlit_app.py
```

The app opens in your browser at `http://localhost:8501`.

1. **Select processes** in the sidebar (grouped by category).
2. **Adjust parameters** with the sliders — each process has its own expandable section.
3. **Set global parameters**: number of time steps, number of sample paths, and ACF max lags.
4. The main area shows the time series chart, summary statistics, and the ACF plot.

### Project Structure

```
├── config.py                        # Central configuration (defaults, slider ranges, colours)
├── streamlit_app.py                 # Streamlit frontend (UI, charts, ACF)
├── arma.py                          # General ARMA(p,q) generator + AR(1), AR(2), MA(1), ARMA(1,1) wrappers
├── white_noise.py                   # White Noise generator
├── random_walk.py                   # Random Walk generator
├── random_walk_drift.py             # Random Walk with Drift generator
├── brownian_motion.py               # Brownian Motion (Wiener Process) generator
├── geometric_brownian_motion.py     # Geometric Brownian Motion generator
├── random_walk_structural_break.py  # Random Walk with Structural Break generator
├── requirements.txt                 # Python dependencies
├── .streamlit/config.toml           # Streamlit dark theme configuration
└── .gitignore
```

---

## Models & Theory

### 1. White Noise

The simplest stochastic process — a sequence of independent, identically distributed (i.i.d.) random variables with no memory and no autocorrelation.

$$X_t = \mu + \sigma \, Z_t, \qquad Z_t \sim \mathcal{N}(0, 1)$$

| Parameter | Meaning |
|-----------|---------|
| $\mu$     | Mean of the distribution |
| $\sigma$  | Standard deviation |

**Key properties:**
- $\mathbb{E}[X_t] = \mu$
- $\text{Var}(X_t) = \sigma^2$
- $\text{ACF}(h) = 0$ for all $h \geq 1$ — no autocorrelation at any lag.

White noise serves as the building block ("innovation") for all other processes in this collection.

---

### 2. Random Walk

The cumulative sum of white noise increments.  The canonical example of a non-stationary process.

$$X_t = X_{t-1} + \sigma \, Z_t = \sum_{s=1}^{t} \sigma \, Z_s$$

| Parameter | Meaning |
|-----------|---------|
| $\sigma$  | Step size (std dev of each increment) |

**Key properties:**
- $\mathbb{E}[X_t] = 0$
- $\text{Var}(X_t) = \sigma^2 \, t$ — variance grows linearly with time.
- The process is **non-stationary**: it has no tendency to return to any level.
- The ACF stays close to 1 for many lags because consecutive values are highly correlated.

---

### 3. Random Walk with Drift

A random walk with an additional deterministic trend.

$$X_t = X_{t-1} + \mu + \sigma \, Z_t = \mu \, t + \sum_{s=1}^{t} \sigma \, Z_s$$

| Parameter | Meaning |
|-----------|---------|
| $\mu$     | Drift per time step (deterministic trend) |
| $\sigma$  | Volatility of the random component |

**Key properties:**
- $\mathbb{E}[X_t] = \mu \, t$ — the expected value grows (or shrinks) linearly.
- $\text{Var}(X_t) = \sigma^2 \, t$
- Positive drift ($\mu > 0$) creates an upward trend; negative drift creates a downward trend.

---

### 4. AR(1) — First-Order Autoregressive Process

The current value depends linearly on the previous value plus an innovation.

$$X_t = c + \varphi \, X_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)$$

| Parameter | Meaning |
|-----------|---------|
| $\varphi$ | AR coefficient — controls persistence |
| $c$       | Constant (intercept) |
| $\sigma$  | Innovation standard deviation |

**Key properties:**
- **Stationary** if $|\varphi| < 1$.  The unconditional mean is $\frac{c}{1 - \varphi}$.
- $\varphi$ close to 1 → strong persistence, slow mean reversion.
- $\varphi = 1$ → unit root, the process becomes a random walk.
- $\varphi < 0$ → the series oscillates around the mean.
- $\text{ACF}(h) = \varphi^h$ — exponential decay.

---

### 5. AR(2) — Second-Order Autoregressive Process

Extends AR(1) by also depending on the value two steps back.

$$X_t = c + \varphi_1 \, X_{t-1} + \varphi_2 \, X_{t-2} + \varepsilon_t$$

| Parameter | Meaning |
|-----------|---------|
| $\varphi_1$ | Coefficient on the first lag |
| $\varphi_2$ | Coefficient on the second lag |
| $c$         | Constant |
| $\sigma$    | Innovation standard deviation |

**Key properties:**
- Stationarity requires the roots of $1 - \varphi_1 z - \varphi_2 z^2 = 0$ to lie outside the unit circle.
- **Complex roots** produce quasi-cyclical behaviour (damped oscillations) — a feature AR(1) cannot generate.
- The ACF shows a damped sinusoidal pattern when roots are complex.

---

### 6. MA(1) — First-Order Moving Average Process

The current value depends on the current and the previous innovation.

$$X_t = \mu + \varepsilon_t + \theta \, \varepsilon_{t-1}, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2)$$

| Parameter | Meaning |
|-----------|---------|
| $\theta$  | MA coefficient |
| $\mu$     | Mean level |
| $\sigma$  | Innovation standard deviation |

**Key properties:**
- **Always stationary**, regardless of $\theta$.
- $\text{Var}(X_t) = \sigma^2 (1 + \theta^2)$
- **Finite memory**: $\text{ACF}(1) = \frac{\theta}{1 + \theta^2}$ and $\text{ACF}(h) = 0$ for $h \geq 2$.
- This sharp cutoff in the ACF after lag 1 is the defining signature of MA(1).

---

### 7. ARMA(1,1) — Combined Autoregressive–Moving Average

Combines one AR and one MA term, showing how both components interact.

$$X_t = c + \varphi \, X_{t-1} + \varepsilon_t + \theta \, \varepsilon_{t-1}$$

| Parameter | Meaning |
|-----------|---------|
| $\varphi$ | AR coefficient |
| $\theta$  | MA coefficient |
| $c$       | Constant |
| $\sigma$  | Innovation standard deviation |

**Key properties:**
- Stationary if $|\varphi| < 1$.
- The ACF does **not** cut off sharply (unlike pure MA) and does **not** decay purely exponentially (unlike pure AR) — it starts with a jump at lag 1 and then decays exponentially.
- ARMA models are more parsimonious than pure AR or MA: they can capture the same autocorrelation structure with fewer parameters.

**General ARMA(p, q):**

All four models above (AR(1), AR(2), MA(1), ARMA(1,1)) are implemented as special cases of a single general ARMA(p, q) generator in `arma.py`:

$$X_t = c + \sum_{i=1}^{p} \varphi_i \, X_{t-i} + \varepsilon_t + \sum_{j=1}^{q} \theta_j \, \varepsilon_{t-j}$$

---

### 8. Brownian Motion (Wiener Process)

The continuous-time analogue of a random walk.  The foundation of modern stochastic calculus.

$$W(t + \Delta t) = W(t) + \sigma \sqrt{\Delta t} \; Z_t$$

| Parameter | Meaning |
|-----------|---------|
| $\sigma$  | Volatility (diffusion coefficient) |
| $\Delta t$ | Time step size |

**Key properties:**
- $W(0) = 0$
- **Independent increments**: $W(t) - W(s)$ is independent of $W(s)$ for $t > s$.
- $W(t) - W(s) \sim \mathcal{N}(0, \, \sigma^2 (t - s))$
- Paths are **continuous** but **nowhere differentiable**.
- $\text{Var}(W(t)) = \sigma^2 \, t$

---

### 9. Geometric Brownian Motion (GBM)

The standard model for stock prices in the Black-Scholes framework.  Unlike standard Brownian motion, GBM is **always positive** — an essential property for prices.

$$S(t) = S_0 \exp\!\left[\left(\mu - \tfrac{1}{2}\sigma^2\right) t + \sigma \, W(t)\right]$$

Equivalently in differential form (the Black-Scholes SDE):

$$dS = \mu \, S \, dt + \sigma \, S \, dW$$

| Parameter | Meaning |
|-----------|---------|
| $\mu$     | Drift (annualised expected return) |
| $\sigma$  | Volatility (annualised) |
| $S_0$     | Initial price |
| $\Delta t$ | Time step |

**Key properties:**
- $S(t) > 0$ always — the process is multiplicative.
- Log-returns $\ln\!\frac{S(t+\Delta t)}{S(t)} \sim \mathcal{N}\!\left((\mu - \tfrac{1}{2}\sigma^2)\Delta t, \; \sigma^2 \Delta t\right)$
- $\mathbb{E}[S(t)] = S_0 \, e^{\mu t}$
- The drift correction $-\frac{1}{2}\sigma^2$ comes from **Itô's lemma** (the difference between the arithmetic and geometric mean of log-normal variables).

---

### 10. Random Walk with Structural Break

A random walk where the drift and volatility change at a specified break point — a simple regime-switching model.

$$X_t = X_{t-1} + \mu_k + \sigma_k \, Z_t, \qquad k = \begin{cases} 1 & t \leq T^* \\ 2 & t > T^* \end{cases}$$

where $T^* = \lfloor \text{break\_point} \times T \rfloor$ is the time of the structural break.

| Parameter | Meaning |
|-----------|---------|
| $\mu_1$    | Drift before the break |
| $\mu_2$    | Drift after the break |
| $\sigma_1$ | Volatility before the break |
| $\sigma_2$ | Volatility after the break |
| break_point | Fraction of the series where the switch occurs |

**Key properties:**
- Models **regime changes** such as policy shifts, financial crises, or market structure changes.
- A sudden change in drift shifts the trend direction.
- A sudden change in volatility is visible as a change in the "thickness" of the path.
- Standard unit-root tests (ADF, PP) can be unreliable in the presence of structural breaks — specialised tests (Zivot-Andrews, Perron) are required.
