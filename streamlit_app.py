"""
Stochastic Processes Explorer — Streamlit Application.

Interactive dashboard for simulating and visualising stochastic
time series.  Processes are selected in the sidebar, parameters
are controlled via sliders, and the main area shows the sample
paths together with their autocorrelation function (ACF).
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go

from config import PROCESS_CONFIG, DEFAULTS, NEON_COLORS
from white_noise import generate as generate_white_noise
from random_walk import generate as generate_random_walk
from random_walk_drift import generate as generate_random_walk_drift
from arma import generate_ar1, generate_ar2, generate_ma1, generate_arma11
from brownian_motion import generate as generate_brownian_motion
from geometric_brownian_motion import generate as generate_geometric_brownian_motion
from random_walk_structural_break import generate as generate_random_walk_structural_break

# Map each process name to its generator function
GENERATORS = {
    "White Noise": generate_white_noise,
    "Random Walk": generate_random_walk,
    "Random Walk with Drift": generate_random_walk_drift,
    "AR(1)": generate_ar1,
    "AR(2)": generate_ar2,
    "MA(1)": generate_ma1,
    "ARMA(1,1)": generate_arma11,
    "Brownian Motion": generate_brownian_motion,
    "Geometric Brownian Motion": generate_geometric_brownian_motion,
    "Random Walk with Structural Break": generate_random_walk_structural_break,
}

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Stochastic Processes Explorer",
    page_icon="◈",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS for the dark / neon premium look
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(160deg, #060612 0%, #0d0d24 40%, #0a0a14 100%);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #08081a 0%, #0e0e28 100%);
        border-right: 1px solid rgba(0, 255, 255, 0.08);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
        font-size: 1.3rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        background: linear-gradient(90deg, #00FFFF 0%, #FF00FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        background: linear-gradient(135deg, #00FFFF 0%, #7B68EE 50%, #FF00FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
        padding-bottom: 0;
    }
    .sub-title {
        font-size: 0.95rem;
        color: rgba(224, 224, 224, 0.45);
        letter-spacing: 0.08em;
        margin-top: 0;
    }

    .process-badge {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-right: 6px;
        margin-bottom: 4px;
        border: 1px solid;
    }

    .stat-card {
        background: rgba(17, 17, 38, 0.6);
        border: 1px solid rgba(0, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        text-align: center;
    }
    .stat-card .label {
        font-size: 0.72rem;
        color: rgba(224, 224, 224, 0.4);
        text-transform: uppercase;
        letter-spacing: 0.1em;
    }
    .stat-card .value {
        font-size: 1.5rem;
        font-weight: 600;
        color: #e0e0e0;
    }

    div[data-testid="stExpander"] {
        background: rgba(17, 17, 38, 0.35);
        border: 1px solid rgba(0, 255, 255, 0.06);
        border-radius: 10px;
    }

    section[data-testid="stSidebar"] .stSlider > div > div {
        color: #00FFFF;
    }

    .section-header {
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        color: rgba(0, 255, 255, 0.5);
        border-bottom: 1px solid rgba(0, 255, 255, 0.08);
        padding-bottom: 8px;
        margin-top: 32px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helper: compute the autocorrelation function
# ---------------------------------------------------------------------------


def compute_acf(time_series: np.ndarray, max_lags: int = 40) -> np.ndarray:
    """Compute the sample autocorrelation function for a 1-D time series.

    Parameters
    ----------
    time_series : np.ndarray
        One-dimensional array of observations.
    max_lags : int
        Maximum number of lags to compute.

    Returns
    -------
    np.ndarray
        ACF values from lag 0 to lag max_lags.
    """
    n_observations = len(time_series)

    # Centre the series by subtracting its mean
    centred_series = time_series - np.mean(time_series)

    # Full cross-correlation of the centred series with itself
    full_correlation = np.correlate(centred_series, centred_series, mode="full")

    # Keep only the non-negative lags (second half of the symmetric output)
    positive_lags = full_correlation[n_observations - 1:]

    # Normalise so that ACF at lag 0 equals 1
    if positive_lags[0] == 0:
        return np.zeros(min(max_lags + 1, n_observations))
    positive_lags = positive_lags / positive_lags[0]

    return positive_lags[: max_lags + 1]


# ---------------------------------------------------------------------------
# Plotly layout template (shared by all charts)
# ---------------------------------------------------------------------------

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(6,6,18,0.85)",
    font=dict(family="Inter, sans-serif", color="#c0c0c0", size=12),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zerolinecolor="rgba(255,255,255,0.06)",
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zerolinecolor="rgba(255,255,255,0.06)",
    ),
    legend=dict(
        bgcolor="rgba(10,10,26,0.7)",
        bordercolor="rgba(0,255,255,0.1)",
        borderwidth=1,
        font=dict(size=11),
    ),
    margin=dict(l=50, r=30, t=40, b=40),
    hoverlabel=dict(
        bgcolor="#111126",
        bordercolor="rgba(0,255,255,0.2)",
        font_size=12,
    ),
)


# ===========================================================================
# SIDEBAR — process selection and parameter sliders
# ===========================================================================

with st.sidebar:
    st.markdown("# ◈ Controls")

    st.markdown(
        '<div class="section-header">Process Selection</div>',
        unsafe_allow_html=True,
    )

    # Group processes by category so the multi-selects are organised
    categories: dict[str, list[str]] = {}
    for process_name, process_config in PROCESS_CONFIG.items():
        category = process_config["category"]
        categories.setdefault(category, []).append(process_name)

    selected_processes: list[str] = []
    for category_name, process_names in categories.items():
        selected_processes += st.multiselect(
            category_name,
            process_names,
            default=[],
            key=f"multiselect_{category_name}",
        )

    # --- global parameters ---

    st.markdown(
        '<div class="section-header">Global Parameters</div>',
        unsafe_allow_html=True,
    )

    n_steps = st.slider("Time Steps", 50, 2000, DEFAULTS["n_steps"], step=50)
    n_processes = st.slider("Number of Paths", 1, 250, DEFAULTS["n_processes"])
    max_lags = st.slider("ACF  Max Lags", 5, 100, DEFAULTS["max_lags"])

    # --- per-process parameters ---

    process_params: dict[str, dict] = {}

    if selected_processes:
        st.markdown(
            '<div class="section-header">Process Parameters</div>',
            unsafe_allow_html=True,
        )

    for process_name in selected_processes:
        config = PROCESS_CONFIG[process_name]
        with st.expander(f"⬡  {process_name}", expanded=True):
            st.caption(config["description"])
            params: dict = {}
            for param_name, param_config in config["params"].items():
                display_format = param_config.get("format", None)
                params[param_name] = st.slider(
                    param_config["label"],
                    min_value=param_config["min"],
                    max_value=param_config["max"],
                    value=param_config["default"],
                    step=param_config["step"],
                    format=display_format,
                    key=f"{process_name}_{param_name}",
                )
            process_params[process_name] = params


# ===========================================================================
# MAIN AREA — title, charts, statistics
# ===========================================================================

st.markdown(
    '<p class="main-title">Stochastic Processes Explorer</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-title">Interactive simulation of stochastic time series</p>',
    unsafe_allow_html=True,
)

# Show a hint when nothing is selected yet
if not selected_processes:
    st.info("Select at least one process in the sidebar to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# Coloured badges for the selected processes
# ---------------------------------------------------------------------------

badge_html = ""
for process_index in range(len(selected_processes)):
    name = selected_processes[process_index]
    color = NEON_COLORS[process_index % len(NEON_COLORS)]
    badge_html += (
        f'<span class="process-badge" '
        f'style="color:{color}; border-color:{color}40;">'
        f"{name}</span>"
    )
st.markdown(badge_html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Generate the data for every selected process
# ---------------------------------------------------------------------------

all_data: dict[str, np.ndarray] = {}
for process_name in selected_processes:
    generator_function = GENERATORS[process_name]
    params = process_params.get(process_name, {})
    all_data[process_name] = generator_function(n_steps, n_processes, **params)

# ---------------------------------------------------------------------------
# Main time-series chart
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="section-header">Time Series Paths</div>',
    unsafe_allow_html=True,
)

time_series_figure = go.Figure()

for process_index in range(len(selected_processes)):
    process_name = selected_processes[process_index]
    data = all_data[process_name]
    color = NEON_COLORS[process_index % len(NEON_COLORS)]

    for path_index in range(n_processes):
        is_first_path = path_index == 0

        # Only the first path of each process shows in the legend;
        # additional paths share the same legend group and are dimmed
        time_series_figure.add_trace(
            go.Scatter(
                y=data[:, path_index],
                mode="lines",
                name=process_name if is_first_path else None,
                showlegend=is_first_path,
                legendgroup=process_name,
                line=dict(
                    color=color,
                    width=1.4 if is_first_path else 0.8,
                ),
                opacity=1.0 if is_first_path else max(0.08, 0.6 / np.sqrt(n_processes)),
                hovertemplate=(
                    f"<b>{process_name}</b>  Path {path_index + 1}<br>"
                    f"t=%{{x}}<br>Value=%{{y:.4f}}<extra></extra>"
                ),
            )
        )

time_series_figure.update_layout(
    **PLOTLY_LAYOUT,
    height=520,
    xaxis_title="t",
    yaxis_title="X(t)",
    legend_title_text="Processes",
)
st.plotly_chart(time_series_figure, width="stretch")

# ---------------------------------------------------------------------------
# Summary statistics (first path of each process)
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="section-header">Statistics  (Path 1)</div>',
    unsafe_allow_html=True,
)

stat_columns = st.columns(len(selected_processes))

for process_index in range(len(selected_processes)):
    process_name = selected_processes[process_index]
    first_path = all_data[process_name][:, 0]
    color = NEON_COLORS[process_index % len(NEON_COLORS)]

    with stat_columns[process_index]:
        mean_value = np.mean(first_path)
        std_value = np.std(first_path)
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="label" style="color:{color}90;">{process_name}</div>
                <div class="value" style="color:{color};">{mean_value:.3f}</div>
                <div class="label">Mean</div>
                <div class="value" style="font-size:1.1rem; color:{color}cc;">{std_value:.3f}</div>
                <div class="label">Std</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Autocorrelation function (ACF) chart
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="section-header">Autocorrelation Function  (ACF, Path 1)</div>',
    unsafe_allow_html=True,
)

# 95 % confidence band under the null hypothesis of white noise
confidence_band = 1.96 / np.sqrt(n_steps)

acf_figure = go.Figure()

# Draw the horizontal confidence bands as dashed lines
acf_figure.add_hline(
    y=confidence_band,
    line=dict(color="rgba(255,255,255,0.15)", dash="dot", width=1),
)
acf_figure.add_hline(
    y=-confidence_band,
    line=dict(color="rgba(255,255,255,0.15)", dash="dot", width=1),
)

total_selected = len(selected_processes)

for process_index in range(total_selected):
    process_name = selected_processes[process_index]
    first_path = all_data[process_name][:, 0]
    acf_values = compute_acf(first_path, max_lags)
    color = NEON_COLORS[process_index % len(NEON_COLORS)]
    lags = np.arange(len(acf_values))

    # Offset each process slightly so grouped bars don't overlap
    bar_offset = process_index * 0.15 - 0.15 * (total_selected - 1) / 2

    acf_figure.add_trace(
        go.Bar(
            x=lags + bar_offset,
            y=acf_values,
            name=process_name,
            marker_color=color,
            opacity=0.85,
            width=max(0.12, 0.8 / total_selected),
            hovertemplate=(
                f"<b>{process_name}</b><br>"
                f"Lag=%{{x:.0f}}<br>ACF=%{{y:.4f}}<extra></extra>"
            ),
        )
    )

acf_figure.update_layout(
    **PLOTLY_LAYOUT,
    height=380,
    xaxis_title="Lag",
    yaxis_title="ACF",
    barmode="group",
    legend_title_text="Processes",
)
st.plotly_chart(acf_figure, width="stretch")
