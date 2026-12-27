# ============================================================
# OPTIONS PRICING & GREEKS ANALYTICS DASHBOARD
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import yfinance as yf
import ast

from pathlib import Path
from scipy.stats import norm
from scipy.optimize import brentq
from datetime import date, timedelta


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Options Pricing Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. LOAD FUNCTIONS FROM EXISTING PYTHON FILE
# ============================================================

# Load function definitions without executing the original
# terminal prompts, browser charts or automatic calculations.

engine_path = Path(__file__).with_name(
    "options_pricing_engine.py"
)

source_code = engine_path.read_text(encoding="utf-8")

parsed_code = ast.parse(source_code)

functions = [

    node for node in parsed_code.body

    if isinstance(node, ast.FunctionDef)

]

engine_module = ast.Module(
    body=functions,
    type_ignores=[]
)

exec(
    compile(engine_module, str(engine_path), "exec"),
    globals()
)


# ============================================================
# 3. DASHBOARD STYLING
# ============================================================

st.markdown("""

<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stMetric"] {
    background-color: #172033;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
    font-size: 28px;
}

[data-testid="stMetricLabel"] {
    color: #E2E8F0;
}

</style>

""", unsafe_allow_html=True)


# ============================================================
# 4. DASHBOARD TITLE
# ============================================================

st.title("Options Pricing & Greeks Analytics")

st.caption(
    "Black-Scholes-Merton | Binomial Tree | "
    "Monte Carlo Simulation | Volatility Analytics"
)

st.divider()


# ============================================================
# 5. SIDEBAR - MARKET SELECTION
# ============================================================

st.sidebar.title("Market Parameters")

index_options = {

    "NIFTY 50": "^NSEI",

    "BANK NIFTY": "^NSEBANK"

}

selected_index = st.sidebar.selectbox(

    "Select Underlying",

    list(index_options.keys())

)

ticker = index_options[selected_index]


# ============================================================
# 6. FETCH HISTORICAL MARKET DATA
# ============================================================

@st.cache_data(ttl=1800)
def load_data(ticker):

    data = fetch_market_data(
        ticker,
        period="2y"
    )

    data = calculate_historical_volatility(data)

    return data


if st.sidebar.button("Refresh Market Data"):

    load_data.clear()


try:

    data = load_data(ticker)

except Exception as error:

    st.error(f"Market data unavailable: {error}")

    st.stop()


latest_close = float(data["Close"].iloc[-1])

latest_date = data.index[-1].date()


# ============================================================
# 7. SIDEBAR - OPTION PARAMETERS
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Option Contract")

S = st.sidebar.number_input(

    "Underlying Spot Price",

    min_value=1.0,

    value=round(latest_close, 2),

    step=10.0

)

strike_interval = 50 if selected_index == "NIFTY 50" else 100

default_strike = round(
    S / strike_interval
) * strike_interval

K = st.sidebar.number_input(

    "Strike Price",

    min_value=1.0,

    value=float(default_strike),

    step=float(strike_interval)

)

expiry_date = st.sidebar.date_input(

    "Expiry Date",

    value=date.today() + timedelta(days=7),

    min_value=date.today() + timedelta(days=1)

)

days = (expiry_date - date.today()).days

T = days / 365

st.sidebar.info(
    f"Days to Expiry: {days}"
)


# ============================================================
# 8. SIDEBAR - VOLATILITY PARAMETERS
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Volatility Settings")

volatility_window = st.sidebar.selectbox(

    "Historical Volatility Window",

    [10, 20, 30, 60],

    index=1

)

historical_volatility = float(

    data[f"HV_{volatility_window}D"].iloc[-1]

)

volatility_method = st.sidebar.radio(

    "Volatility Source",

    ["Historical Volatility", "Manual Volatility"]

)

if volatility_method == "Historical Volatility":

    sigma = historical_volatility

else:

    sigma = st.sidebar.number_input(

        "Annualised Volatility (%)",

        min_value=0.1,

        value=15.0,

        step=0.5

    ) / 100


# ============================================================
# 9. SIDEBAR - INTEREST RATE AND DIVIDEND
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Pricing Assumptions")

r = st.sidebar.number_input(

    "Risk-Free Rate (%)",

    value=6.5,

    step=0.1

) / 100

q = st.sidebar.number_input(

    "Dividend Yield (%)",

    value=1.2,

    step=0.1

) / 100


# ============================================================
# 10. SIDEBAR - MODEL PARAMETERS
# ============================================================

st.sidebar.divider()

st.sidebar.subheader("Model Settings")

tree_steps = st.sidebar.select_slider(

    "Binomial Tree Steps",

    options=[100, 200, 500, 750, 1000],

    value=500

)

simulations = st.sidebar.select_slider(

    "Monte Carlo Simulations",

    options=[10000, 25000, 50000, 100000, 250000, 500000],

    value=100000

)


# ============================================================
# 11. CALCULATING OPTION PRICES
# ============================================================

try:

    # Black-Scholes-Merton

    bs_call = black_scholes(
        S, K, T, r, sigma, q, "call"
    )

    bs_put = black_scholes(
        S, K, T, r, sigma, q, "put"
    )

    # Binomial Tree

    tree_call = binomial_tree(

        S, K, T, r, sigma, q,

        N=tree_steps,

        option_type="call"

    )

    tree_put = binomial_tree(

        S, K, T, r, sigma, q,

        N=tree_steps,

        option_type="put"

    )

    # Monte Carlo

    mc_call = monte_carlo_pricing(

        S, K, T, r, sigma, q,

        simulations=simulations,

        option_type="call",

        seed=42

    )

    mc_put = monte_carlo_pricing(

        S, K, T, r, sigma, q,

        simulations=simulations,

        option_type="put",

        seed=42

    )

except ValueError as error:

    st.error(str(error))

    st.stop()


# ============================================================
# 12. CALCULATING OPTION GREEKS
# ============================================================

call_greeks = calculate_greeks(

    S, K, T, r, sigma, q, "call"

)

put_greeks = calculate_greeks(

    S, K, T, r, sigma, q, "put"

)


# ============================================================
# 13. MARKET OVERVIEW
# ============================================================

st.subheader(f"{selected_index} — Market Overview")

st.caption(
    f"Latest available historical close: {latest_date} | "
    f"Source: Yahoo Finance"
)

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(

    "Spot Price",

    f"{S:,.2f}"

)

col2.metric(

    "Strike Price",

    f"{K:,.0f}"

)

col3.metric(

    "Days to Expiry",

    f"{days}"

)

col4.metric(

    "Model Volatility",

    f"{sigma:.2%}"

)

col5.metric(

    "Risk-Free Rate",

    f"{r:.2%}"

)

st.divider()


# ============================================================
# 14. OPTION PREMIUM OVERVIEW
# ============================================================

st.subheader("Theoretical Option Premiums")

col1, col2, col3, col4 = st.columns(4)

col1.metric(

    "Call Premium",

    f"₹{bs_call:,.2f}"

)

col2.metric(

    "Put Premium",

    f"₹{bs_put:,.2f}"

)

col3.metric(

    "Call Delta",

    f"{call_greeks['Delta']:.4f}"

)

col4.metric(

    "Put Delta",

    f"{put_greeks['Delta']:.4f}"

)

st.divider()


# ============================================================
# 15. DASHBOARD TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([

    "Pricing Models",

    "Option Greeks",

    "Historical Volatility",

    "Market Comparison"

])


# ============================================================
# 16. TAB 1 - PRICING MODELS
# ============================================================

with tab1:

    st.subheader("Multi-Model Pricing Comparison")

    model_df = pd.DataFrame({

        "Pricing Model": [

            "Black-Scholes",

            "Binomial Tree",

            "Monte Carlo"

        ],

        "Call Price": [

            bs_call,

            tree_call,

            mc_call["Price"]

        ],

        "Put Price": [

            bs_put,

            tree_put,

            mc_put["Price"]

        ]

    })

    model_df["Call Absolute Error"] = abs(

        model_df["Call Price"] - bs_call

    )

    model_df["Put Absolute Error"] = abs(

        model_df["Put Price"] - bs_put

    )

    st.dataframe(

        model_df.round(6),

        hide_index=True

    )

    fig = go.Figure()

    fig.add_trace(

        go.Bar(

            x=model_df["Pricing Model"],

            y=model_df["Call Price"],

            name="Call Option",

            marker_color="#00CC96",

            text=model_df["Call Price"].round(2),

            textposition="outside"

        )

    )

    fig.add_trace(

        go.Bar(

            x=model_df["Pricing Model"],

            y=model_df["Put Price"],

            name="Put Option",

            marker_color="#EF553B",

            text=model_df["Put Price"].round(2),

            textposition="outside"

        )

    )

    fig.update_layout(

        title="Option Premium Comparison",

        template="plotly_dark",

        barmode="group",

        height=500,

        yaxis_title="Option Premium"

    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Monte Carlo Confidence Intervals")

    mc_df = pd.DataFrame({

        "Option": ["Call", "Put"],

        "Price": [

            mc_call["Price"],

            mc_put["Price"]

        ],

        "Standard Error": [

            mc_call["Standard Error"],

            mc_put["Standard Error"]

        ],

        "Lower 95% CI": [

            mc_call["Lower CI"],

            mc_put["Lower CI"]

        ],

        "Upper 95% CI": [

            mc_call["Upper CI"],

            mc_put["Upper CI"]

        ]

    })

    st.dataframe(mc_df.round(6), hide_index=True)

    st.download_button(

        "Download Pricing Results",

        model_df.to_csv(index=False),

        "option_pricing_results.csv",

        "text/csv"

    )


# ============================================================
# 17. TAB 2 - OPTION GREEKS
# ============================================================

with tab2:

    st.subheader("Option Greeks Analytics")

    greeks_df = pd.DataFrame({

        "Call Option": call_greeks,

        "Put Option": put_greeks

    })

    st.dataframe(greeks_df.round(6))

    selected_greek = st.selectbox(

        "Select Greek",

        ["Delta", "Gamma", "Theta", "Vega", "Rho", "Price"]

    )

    spot_prices = np.linspace(

        S * 0.85,

        S * 1.15,

        150

    )

    greek_data = generate_greeks_data(

        spot_prices, K, T, r, sigma, q

    )

    greek_fig = go.Figure()

    greek_fig.add_trace(

        go.Scatter(

            x=greek_data["Spot"],

            y=greek_data[f"Call {selected_greek}"],

            name="Call Option",

            line=dict(

                color="#00CC96",

                width=3

            )

        )

    )

    greek_fig.add_trace(

        go.Scatter(

            x=greek_data["Spot"],

            y=greek_data[f"Put {selected_greek}"],

            name="Put Option",

            line=dict(

                color="#EF553B",

                width=3,

                dash="dash"

            )

        )

    )

    greek_fig.add_vline(

        x=S,

        line_dash="dash",

        line_color="cyan",

        annotation_text="Spot"

    )

    greek_fig.add_vline(

        x=K,

        line_dash="dot",

        line_color="gold",

        annotation_text="Strike"

    )

    greek_fig.update_layout(

        title=f"{selected_greek} vs Underlying Price",

        template="plotly_dark",

        height=550,

        xaxis_title="Underlying Price",

        yaxis_title=selected_greek,

        hovermode="x unified"

    )

    st.plotly_chart(

        greek_fig,

        use_container_width=True

    )

    st.caption(
        "Theta is quoted per calendar day. "
        "Vega and Rho are quoted per percentage point."
    )


# ============================================================
# 18. TAB 3 - HISTORICAL VOLATILITY
# ============================================================

with tab3:

    st.subheader("Historical Volatility Analytics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "10-Day HV",

        f"{data['HV_10D'].iloc[-1]:.2%}"

    )

    col2.metric(

        "20-Day HV",

        f"{data['HV_20D'].iloc[-1]:.2%}"

    )

    col3.metric(

        "30-Day HV",

        f"{data['HV_30D'].iloc[-1]:.2%}"

    )

    col4.metric(

        "60-Day HV",

        f"{data['HV_60D'].iloc[-1]:.2%}"

    )

    price_fig = go.Figure()

    price_fig.add_trace(

        go.Scatter(

            x=data.index,

            y=data["Close"],

            name=selected_index,

            line=dict(color="#00CC96", width=2)

        )

    )

    price_fig.update_layout(

        title=f"{selected_index} Historical Prices",

        template="plotly_dark",

        height=450,

        yaxis_title="Closing Price"

    )

    st.plotly_chart(

        price_fig,

        use_container_width=True

    )

    hv_fig = go.Figure()

    colors = {

        10: "#00CC96",

        20: "#EF553B",

        30: "#FFA15A",

        60: "#AB63FA"

    }

    for window in [10, 20, 30, 60]:

        hv_fig.add_trace(

            go.Scatter(

                x=data.index,

                y=data[f"HV_{window}D"] * 100,

                name=f"{window}-Day HV",

                line=dict(

                    color=colors[window],

                    width=2

                )

            )

        )

    hv_fig.update_layout(

        title="Rolling Annualised Historical Volatility",

        template="plotly_dark",

        height=500,

        yaxis_title="Volatility (%)",

        hovermode="x unified"

    )

    st.plotly_chart(

        hv_fig,

        use_container_width=True

    )

    st.download_button(

        "Download Historical Data",

        data.to_csv(),

        "historical_market_data.csv",

        "text/csv"

    )


# ============================================================
# 19. TAB 4 - MARKET COMPARISON
# ============================================================

with tab4:

    st.subheader("Market vs Theoretical Pricing")

    st.info(
        "Enter observed premiums for the same strike and expiry. "
        "Ensure the spot price corresponds to the quote time."
    )

    col1, col2 = st.columns(2)

    observed_call = col1.number_input(

        "Observed Call Premium",

        min_value=0.0,

        value=0.0,

        step=0.05

    )

    observed_put = col2.number_input(

        "Observed Put Premium",

        min_value=0.0,

        value=0.0,

        step=0.05

    )

    if observed_call > 0 and observed_put > 0:

        try:

            call_iv = implied_volatility(

                observed_call,

                S, K, T, r, q,

                "call"

            )

            put_iv = implied_volatility(

                observed_put,

                S, K, T, r, q,

                "put"

            )

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "Call IV",

                f"{call_iv:.2%}"

            )

            col2.metric(

                "Put IV",

                f"{put_iv:.2%}"

            )

            col3.metric(

                "Historical Volatility",

                f"{historical_volatility:.2%}"

            )

            comparison_df = model_df[

                ["Pricing Model", "Call Price", "Put Price"]

            ].copy()

            comparison_df["Call Difference"] = (

                observed_call - comparison_df["Call Price"]

            )

            comparison_df["Put Difference"] = (

                observed_put - comparison_df["Put Price"]

            )

            st.dataframe(

                comparison_df.round(4),

                hide_index=True

            )

            # Put-call parity verification

            parity_gap = (

                observed_call - observed_put

                - (

                    S * np.exp(-q * T)

                    - K * np.exp(-r * T)

                )

            )

            st.metric(

                "Put-Call Parity Deviation",

                f"{parity_gap:.4f} points"

            )

            if abs(parity_gap) > 1:

                st.warning(

                    "Parity deviation exceeds the illustrative "
                    "one-point threshold. Check quote timestamps, "
                    "expiry, interest rates and dividend assumptions."

                )

            else:

                st.success(

                    "Parity deviation is within one point."

                )

            st.download_button(

                "Download Market Comparison",

                comparison_df.to_csv(index=False),

                "market_comparison.csv",

                "text/csv"

            )

        except ValueError as error:

            st.error(str(error))


# ============================================================
# 20. FOOTER
# ============================================================

st.divider()

st.caption(

    "Options Pricing & Greeks Analytics | "

    "Developed by Kushal Dutia | "

    "Python • Streamlit • Plotly"

)

# ============================================================
# PHASE 13: ADVANCED QUANTITATIVE FINANCE ANALYTICS
# ============================================================

from plotly.subplots import make_subplots

st.divider()

st.header("Advanced Quantitative Analytics")

st.caption(
    "Numerical Methods | Model Validation | "
    "Variance Reduction | Dynamic Hedging"
)


# ============================================================
# 21. ADVANCED ANALYTICS TABS
# ============================================================

tab5, tab6, tab7, tab8, tab9 = st.tabs([

    "Pricing Heatmaps",
    "Monte Carlo Simulation",
    "Model Convergence",
    "Numerical Validation",
    "Quantitative Research"

])


# ============================================================
# 22. INTERACTIVE OPTION PRICING HEATMAPS
# ============================================================

with tab5:

    st.subheader("Option Pricing Sensitivity Analysis")

    st.caption(
        "Sensitivity of option premiums to simultaneous "
        "changes in underlying price and volatility."
    )

    spot_range = np.linspace(
        S * 0.90,
        S * 1.10,
        51
    )

    volatility_range = np.linspace(
        0.05,
        max(0.50, sigma * 1.5),
        46
    )


    @st.cache_data
    def calculate_heatmaps(S, K, T, r, sigma, q):

        spots = np.linspace(
            S * 0.90,
            S * 1.10,
            51
        )

        vols = np.linspace(
            0.05,
            max(0.50, sigma * 1.5),
            46
        )

        spot_grid, vol_grid = np.meshgrid(
            spots,
            vols
        )

        d1 = (

            np.log(spot_grid / K)

            + (r - q + 0.5 * vol_grid**2) * T

        ) / (vol_grid * np.sqrt(T))

        d2 = d1 - vol_grid * np.sqrt(T)

        call_matrix = (

            spot_grid * np.exp(-q * T) * norm.cdf(d1)

            - K * np.exp(-r * T) * norm.cdf(d2)

        )

        put_matrix = (

            K * np.exp(-r * T) * norm.cdf(-d2)

            - spot_grid * np.exp(-q * T) * norm.cdf(-d1)

        )

        return call_matrix, put_matrix


    call_matrix, put_matrix = calculate_heatmaps(
        S, K, T, r, sigma, q
    )


    heatmap_fig = make_subplots(

        rows=1,
        cols=2,

        subplot_titles=(

            "Call Option Heatmap",
            "Put Option Heatmap"

        ),

        horizontal_spacing=0.18

    )


    for col, matrix, option, colorscale in [

        (1, call_matrix, "Call", "Viridis"),

        (2, put_matrix, "Put", "Plasma")

    ]:

        heatmap_fig.add_trace(

            go.Heatmap(

                x=spot_range,

                y=volatility_range * 100,

                z=matrix,

                colorscale=colorscale,

                colorbar=dict(

                    title="Premium",

                    x=0.42 if col == 1 else 1.02,

                    thickness=12

                ),

                hovertemplate=(

                    "Spot: %{x:,.2f}<br>"

                    "Volatility: %{y:.2f}%<br>"

                    "Premium: ₹%{z:,.2f}"

                    "<extra></extra>"

                )

            ),

            row=1,
            col=col

        )

        heatmap_fig.add_vline(

            x=S,

            line_color="white",

            line_dash="dash",

            row=1,
            col=col

        )

        heatmap_fig.add_vline(

            x=K,

            line_color="gold",

            line_dash="dot",

            row=1,
            col=col

        )

        heatmap_fig.add_hline(

            y=sigma * 100,

            line_color="cyan",

            line_dash="dash",

            row=1,
            col=col

        )

        heatmap_fig.add_trace(

            go.Scatter(

                x=[S],

                y=[sigma * 100],

                mode="markers",

                marker=dict(

                    size=12,

                    color="red",

                    symbol="diamond",

                    line=dict(color="white", width=2)

                ),

                showlegend=False,

                name="Current Position"

            ),

            row=1,
            col=col

        )

        heatmap_fig.update_xaxes(

            title_text="Underlying Price",

            row=1,
            col=col

        )

        heatmap_fig.update_yaxes(

            title_text="Annualised Volatility (%)",

            row=1,
            col=col

        )


    heatmap_fig.update_layout(

        template="plotly_dark",

        height=600,

        margin=dict(t=80, b=70)

    )

    st.plotly_chart(

        heatmap_fig,

        use_container_width=True

    )

    st.caption(

        "White dashed line = Spot price | "
        "Yellow dotted line = Strike price | "
        "Cyan dashed line = Model volatility"

    )


# ============================================================
# 23. MONTE CARLO PRICE PATH SIMULATION
# ============================================================

with tab6:

    st.subheader("Geometric Brownian Motion Simulation")

    st.latex(

        r"S_t=S_0e^{(r-q-\frac{1}{2}\sigma^2)t"
        r"+\sigma\sqrt{t}Z}"

    )

    number_paths = st.select_slider(

        "Number of Price Paths",

        options=[25, 50, 100, 150, 200],

        value=100

    )

    price_paths = simulate_price_paths(

        S, T, r, sigma, q,

        paths=number_paths,

        steps=100,

        seed=42

    )

    time_axis = np.linspace(

        0,

        T * 365,

        price_paths.shape[0]

    )

    paths_fig = go.Figure()

    for i in range(number_paths):

        paths_fig.add_trace(

            go.Scatter(

                x=time_axis,

                y=price_paths[:, i],

                mode="lines",

                line=dict(width=1),

                opacity=0.35,

                showlegend=False,

                hoverinfo="skip"

            )

        )


    # Average simulated price path

    paths_fig.add_trace(

        go.Scatter(

            x=time_axis,

            y=np.mean(price_paths, axis=1),

            name="Average Simulated Price",

            mode="lines",

            line=dict(

                color="white",

                width=4

            )

        )

    )


    # Theoretical risk-neutral expected price

    expected_path = S * np.exp(

        (r - q) * time_axis / 365

    )

    paths_fig.add_trace(

        go.Scatter(

            x=time_axis,

            y=expected_path,

            name="Theoretical Expected Price",

            line=dict(

                color="gold",

                width=3,

                dash="dash"

            )

        )

    )

    paths_fig.add_hline(

        y=K,

        line_color="orange",

        line_dash="dash",

        annotation_text="Strike Price"

    )

    paths_fig.add_hline(

        y=S,

        line_color="cyan",

        line_dash="dot",

        annotation_text="Current Spot"

    )

    paths_fig.update_layout(

        title="Simulated Underlying Price Paths",

        template="plotly_dark",

        height=550,

        xaxis_title="Days",

        yaxis_title="Underlying Price",

        hovermode="x unified"

    )

    st.plotly_chart(

        paths_fig,

        use_container_width=True

    )


    # ========================================================
    # 24. TERMINAL PRICE DISTRIBUTION
    # ========================================================

    st.subheader("Distribution of Terminal Prices")

    terminal_prices = mc_call["Terminal Prices"]

    mean_terminal = np.mean(terminal_prices)

    median_terminal = np.median(terminal_prices)

    theoretical_terminal = S * np.exp((r - q) * T)

    terminal_std = np.std(terminal_prices)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(

        "Mean Terminal Price",

        f"{mean_terminal:,.2f}"

    )

    col2.metric(

        "Median Terminal Price",

        f"{median_terminal:,.2f}"

    )

    col3.metric(

        "Expected Terminal Price",

        f"{theoretical_terminal:,.2f}"

    )

    col4.metric(

        "Standard Deviation",

        f"{terminal_std:,.2f}"

    )


    terminal_fig = go.Figure()

    terminal_fig.add_trace(

        go.Histogram(

            x=terminal_prices,

            nbinsx=100,

            marker_color="#00CC96",

            opacity=0.80,

            name="Terminal Prices"

        )

    )

    terminal_fig.add_vline(

        x=S,

        line_color="cyan",

        line_dash="dash",

        annotation_text="Spot"

    )

    terminal_fig.add_vline(

        x=K,

        line_color="gold",

        line_dash="dash",

        annotation_text="Strike"

    )

    terminal_fig.add_vline(

        x=mean_terminal,

        line_color="white",

        line_dash="dot",

        annotation_text="Mean",

        annotation_position="bottom right"

    )

    terminal_fig.update_layout(

        title="Monte Carlo Terminal Price Distribution",

        template="plotly_dark",

        height=500,

        xaxis_title="Terminal Price",

        yaxis_title="Frequency",

        bargap=0.05

    )

    st.plotly_chart(

        terminal_fig,

        use_container_width=True

    )


    # ========================================================
    # 25. RISK-NEUTRAL PROBABILITIES
    # ========================================================

    st.subheader("Risk-Neutral Expiry Probabilities")

    call_probability = np.mean(terminal_prices > K)

    put_probability = np.mean(terminal_prices < K)

    d1, d2 = calculate_d1_d2(

        S, K, T, r, sigma, q

    )

    probability_df = pd.DataFrame({

        "Option": [

            "Call",
            "Put"

        ],

        "Monte Carlo Probability (%)": [

            call_probability * 100,

            put_probability * 100

        ],

        "Analytical Probability (%)": [

            norm.cdf(d2) * 100,

            norm.cdf(-d2) * 100

        ]

    })

    probability_df["Absolute Error (pp)"] = abs(

        probability_df["Monte Carlo Probability (%)"]

        - probability_df["Analytical Probability (%)"]

    )

    st.dataframe(

        probability_df.round(5),

        hide_index=True

    )


    # ========================================================
    # 26. TERMINAL PRICE PERCENTILES
    # ========================================================

    percentile_levels = [1, 5, 25, 50, 75, 95, 99]

    percentile_df = pd.DataFrame({

        "Percentile": percentile_levels,

        "Terminal Price": np.percentile(

            terminal_prices,

            percentile_levels

        )

    })

    st.dataframe(

        percentile_df.round(2),

        hide_index=True

    )

    st.info(

        "These simulations use risk-neutral probabilities "
        "for derivatives valuation. They are not forecasts "
        "of actual future market prices."

    )


# ============================================================
# 27. MODEL CONVERGENCE ANALYSIS
# ============================================================

with tab7:

    st.subheader("Numerical Model Convergence")

    convergence_option = st.selectbox(

        "Select Option Type",

        ["Call", "Put"],

        key="convergence_option"

    )

    selected_option_type = convergence_option.lower()

    benchmark_price = (

        bs_call if selected_option_type == "call"

        else bs_put

    )


    # ========================================================
    # 28. BINOMIAL TREE CONVERGENCE
    # ========================================================

    import time as timer

    steps_list = [

        10, 20, 30, 50, 75,

        100, 150, 200, 300,

        500, 750, 1000

    ]


    @st.cache_data
    def tree_convergence_analysis(

        S, K, T, r, sigma, q,

        option_type, benchmark

    ):

        results = []

        for steps in steps_list:

            start_time = timer.perf_counter()

            price = binomial_tree(

                S, K, T, r, sigma, q,

                N=steps,

                option_type=option_type,

                exercise_type="european"

            )

            execution_time = (

                timer.perf_counter() - start_time

            ) * 1000

            absolute_error = abs(price - benchmark)

            relative_error = (

                absolute_error / benchmark * 100

                if benchmark > 1e-8

                else np.nan

            )

            results.append({

                "Steps": steps,

                "Option Price": price,

                "Absolute Error": absolute_error,

                "Relative Error (%)": relative_error,

                "Runtime (ms)": execution_time

            })

        return pd.DataFrame(results)


    try:

        tree_convergence_df = tree_convergence_analysis(

            S, K, T, r, sigma, q,

            selected_option_type,

            benchmark_price

        )

    except ValueError as error:

        st.warning(str(error))

        tree_convergence_df = pd.DataFrame()


    if not tree_convergence_df.empty:

        st.subheader("Binomial Tree Convergence")

        tree_fig = go.Figure()

        tree_fig.add_trace(

            go.Scatter(

                x=tree_convergence_df["Steps"],

                y=tree_convergence_df["Option Price"],

                mode="lines+markers",

                name="Binomial Tree",

                line=dict(

                    color="#00CC96",

                    width=3

                )

            )

        )

        tree_fig.add_hline(

            y=benchmark_price,

            line_dash="dash",

            line_color="gold",

            annotation_text="Black-Scholes Benchmark"

        )

        tree_fig.update_layout(

            template="plotly_dark",

            height=450,

            xaxis_title="Number of Steps",

            yaxis_title="Option Premium"

        )

        st.plotly_chart(

            tree_fig,

            use_container_width=True

        )

        st.dataframe(

            tree_convergence_df.round(6),

            hide_index=True

        )


    # ========================================================
    # 29. MONTE CARLO CONVERGENCE
    # ========================================================

    st.subheader("Monte Carlo Convergence")

    simulation_counts = [

        100,
        500,
        1000,
        5000,
        10000,
        25000,
        50000,
        100000,
        250000,
        500000

    ]


    @st.cache_data
    def mc_convergence_analysis(

        S, K, T, r, sigma, q,

        option_type, benchmark

    ):

        results = []

        for n in simulation_counts:

            start_time = timer.perf_counter()

            result = monte_carlo_pricing(

                S, K, T, r, sigma, q,

                simulations=n,

                option_type=option_type,

                seed=42

            )

            execution_time = (

                timer.perf_counter() - start_time

            ) * 1000

            results.append({

                "Simulations": n,

                "Option Price": result["Price"],

                "Absolute Error": abs(

                    result["Price"] - benchmark

                ),

                "Standard Error": result["Standard Error"],

                "Lower CI": result["Lower CI"],

                "Upper CI": result["Upper CI"],

                "Runtime (ms)": execution_time

            })

        return pd.DataFrame(results)


    mc_convergence_df = mc_convergence_analysis(

        S, K, T, r, sigma, q,

        selected_option_type,

        benchmark_price

    )


    mc_convergence_fig = go.Figure()

    mc_convergence_fig.add_trace(

        go.Scatter(

            x=mc_convergence_df["Simulations"],

            y=mc_convergence_df["Option Price"],

            mode="lines+markers",

            name="Monte Carlo",

            line=dict(

                color="#636EFA",

                width=3

            ),

            error_y=dict(

                type="data",

                array=(

                    1.96 * mc_convergence_df["Standard Error"]

                ),

                visible=True

            )

        )

    )

    mc_convergence_fig.add_hline(

        y=benchmark_price,

        line_dash="dash",

        line_color="gold",

        annotation_text="Black-Scholes Benchmark"

    )

    mc_convergence_fig.update_layout(

        title="Monte Carlo Convergence with 95% Confidence Intervals",

        template="plotly_dark",

        height=500,

        xaxis_title="Number of Simulations",

        yaxis_title="Option Premium",

        xaxis_type="log"

    )

    st.plotly_chart(

        mc_convergence_fig,

        use_container_width=True

    )

    st.dataframe(

        mc_convergence_df.round(6),

        hide_index=True

    )


    # ========================================================
    # 30. EMPIRICAL CONVERGENCE RATE
    # ========================================================

    st.subheader("Empirical Convergence Rate")

    st.latex(

        r"SE(\hat{V}) \propto \frac{1}{\sqrt{N}}"

    )

    valid_mc = mc_convergence_df[

        mc_convergence_df["Standard Error"] > 0

    ].copy()

    if len(valid_mc) >= 2:

        log_n = np.log(

            valid_mc["Simulations"]

        )

        log_se = np.log(

            valid_mc["Standard Error"]

        )

        slope, intercept = np.polyfit(

            log_n,

            log_se,

            1

        )

        fitted_se = np.exp(

            intercept + slope * log_n

        )

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Theoretical Slope",

            "-0.5000"

        )

        col2.metric(

            "Estimated Slope",

            f"{slope:.4f}"

        )

        col3.metric(

            "Absolute Deviation",

            f"{abs(slope + 0.5):.4f}"

        )

        convergence_rate_fig = go.Figure()

        convergence_rate_fig.add_trace(

            go.Scatter(

                x=valid_mc["Simulations"],

                y=valid_mc["Standard Error"],

                mode="markers",

                name="Estimated Standard Error",

                marker=dict(

                    size=10,

                    color="#00CC96"

                )

            )

        )

        convergence_rate_fig.add_trace(

            go.Scatter(

                x=valid_mc["Simulations"],

                y=fitted_se,

                mode="lines",

                name="Fitted Regression",

                line=dict(

                    color="gold",

                    dash="dash"

                )

            )

        )

        convergence_rate_fig.update_layout(

            title="Log-Log Regression of Monte Carlo Standard Error",

            template="plotly_dark",

            height=450,

            xaxis_type="log",

            yaxis_type="log",

            xaxis_title="Number of Simulations",

            yaxis_title="Standard Error"

        )

        st.plotly_chart(

            convergence_rate_fig,

            use_container_width=True

        )

    else:

        st.warning(

            "Insufficient positive standard errors "
            "to estimate convergence."

        )


    # ========================================================
    # 31. COMPUTATIONAL EFFICIENCY
    # ========================================================

    st.subheader("Computational Efficiency")

    if not tree_convergence_df.empty:

        runtime_fig = make_subplots(

            rows=1,

            cols=2,

            subplot_titles=(

                "Binomial Tree Runtime",

                "Monte Carlo Runtime"

            )

        )

        runtime_fig.add_trace(

            go.Scatter(

                x=tree_convergence_df["Steps"],

                y=tree_convergence_df["Runtime (ms)"],

                mode="lines+markers",

                name="Binomial Tree",

                line=dict(color="#00CC96")

            ),

            row=1,
            col=1

        )

        runtime_fig.add_trace(

            go.Scatter(

                x=mc_convergence_df["Simulations"],

                y=mc_convergence_df["Runtime (ms)"],

                mode="lines+markers",

                name="Monte Carlo",

                line=dict(color="#636EFA")

            ),

            row=1,
            col=2

        )

        runtime_fig.update_layout(

            template="plotly_dark",

            height=450,

            showlegend=False

        )

        runtime_fig.update_yaxes(

            title_text="Runtime (ms)"

        )

        runtime_fig.update_xaxes(

            title_text="Steps",

            row=1,
            col=1

        )

        runtime_fig.update_xaxes(

            title_text="Simulations",

            row=1,
            col=2

        )

        st.plotly_chart(

            runtime_fig,

            use_container_width=True

        )

    st.caption(

        "Runtime measurements are indicative and depend "
        "on hardware, system load and implementation."

    )

    st.download_button(

        "Download Monte Carlo Convergence Results",

        mc_convergence_df.to_csv(index=False),

        "monte_carlo_convergence.csv",

        "text/csv"

    )


# ============================================================
# 32. NUMERICAL GREEKS VALIDATION
# ============================================================

with tab8:

    st.subheader("Analytical vs Numerical Greeks")

    st.caption(

        "Validation using central finite difference methods."

    )

    numerical_call = numerical_greeks(

        S, K, T, r, sigma, q, "call"

    )

    numerical_put = numerical_greeks(

        S, K, T, r, sigma, q, "put"

    )

    call_validation = compare_greeks(

        call_greeks,

        numerical_call

    )

    put_validation = compare_greeks(

        put_greeks,

        numerical_put

    )

    st.write("### Call Option")

    st.dataframe(

        call_validation.round(10)

    )

    st.write("### Put Option")

    st.dataframe(

        put_validation.round(10)

    )

    passed_tests = (

        (call_validation["Status"] == "PASSED").sum()

        + (put_validation["Status"] == "PASSED").sum()

    )

    total_tests = (

        len(call_validation) + len(put_validation)

    )

    success_rate = passed_tests / total_tests * 100

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Total Tests",

        total_tests

    )

    col2.metric(

        "Tests Passed",

        int(passed_tests)

    )

    col3.metric(

        "Success Rate",

        f"{success_rate:.2f}%"

    )


    # ========================================================
    # 33. BLACK-SCHOLES PDE VERIFICATION
    # ========================================================

    st.divider()

    st.subheader("Black-Scholes PDE Verification")

    st.latex(

        r"\frac{\partial V}{\partial t}"
        r"+(r-q)S\frac{\partial V}{\partial S}"
        r"+\frac{1}{2}\sigma^2S^2"
        r"\frac{\partial^2V}{\partial S^2}"
        r"-rV=0"

    )

    st.latex(

        r"\Theta+(r-q)S\Delta"
        r"+\frac{1}{2}\sigma^2S^2\Gamma-rV=0"

    )


    def pde_residual(S, K, T, r, sigma, q, option_type):

        greek_values = numerical_greeks(

            S, K, T, r, sigma, q, option_type

        )

        price = black_scholes(

            S, K, T, r, sigma, q, option_type

        )

        delta = greek_values["Delta"]

        gamma = greek_values["Gamma"]

        annual_theta = greek_values["Theta"] * 365

        residual = (

            annual_theta

            + (r - q) * S * delta

            + 0.5 * sigma**2 * S**2 * gamma

            - r * price

        )

        return residual


    call_residual = pde_residual(

        S, K, T, r, sigma, q, "call"

    )

    put_residual = pde_residual(

        S, K, T, r, sigma, q, "put"

    )

    col1, col2 = st.columns(2)

    col1.metric(

        "Call PDE Residual",

        f"{call_residual:.8f}"

    )

    col2.metric(

        "Put PDE Residual",

        f"{put_residual:.8f}"

    )

    st.caption(

        "Residuals close to zero indicate numerical "
        "consistency with the Black-Scholes PDE."

    )


    # ========================================================
    # 34. PDE RESIDUAL ACROSS SPOT PRICES
    # ========================================================

    pde_spots = np.linspace(

        S * 0.90,

        S * 1.10,

        50

    )

    call_residuals = [

        pde_residual(

            spot, K, T, r, sigma, q, "call"

        )

        for spot in pde_spots

    ]

    put_residuals = [

        pde_residual(

            spot, K, T, r, sigma, q, "put"

        )

        for spot in pde_spots

    ]

    pde_fig = go.Figure()

    pde_fig.add_trace(

        go.Scatter(

            x=pde_spots,

            y=call_residuals,

            name="Call PDE Residual",

            line=dict(color="#00CC96")

        )

    )

    pde_fig.add_trace(

        go.Scatter(

            x=pde_spots,

            y=put_residuals,

            name="Put PDE Residual",

            line=dict(

                color="#EF553B",

                dash="dash"

            )

        )

    )

    pde_fig.add_hline(

        y=0,

        line_color="gold",

        line_dash="dot"

    )

    pde_fig.update_layout(

        title="Numerical PDE Residual Across Spot Prices",

        template="plotly_dark",

        height=450,

        xaxis_title="Underlying Price",

        yaxis_title="PDE Residual (Points per Year)"

    )

    st.plotly_chart(

        pde_fig,

        use_container_width=True

    )


    # ========================================================
    # 35. PUT-CALL PARITY VALIDATION
    # ========================================================

    st.subheader("Theoretical Put-Call Parity")

    st.latex(

        r"C-P=Se^{-qT}-Ke^{-rT}"

    )

    lhs, rhs, difference, verified = put_call_parity(

        S, K, T, r, q, bs_call, bs_put

    )

    parity_table = pd.DataFrame({

        "Metric": [

            "Call Price - Put Price",

            "Discounted Spot - Discounted Strike",

            "Absolute Difference"

        ],

        "Value": [

            lhs,

            rhs,

            difference

        ]

    })

    st.dataframe(

        parity_table.round(10),

        hide_index=True

    )

    if verified:

        st.success("Theoretical Put-Call Parity Verified")

    else:

        st.warning("Put-Call Parity Verification Failed")


# ============================================================
# 36. QUANTITATIVE RESEARCH
# ============================================================

with tab9:

    st.subheader("Quantitative Research Laboratory")

    research_type = st.radio(

        "Select Research Experiment",

        [

            "Monte Carlo Variance Reduction",

            "Dynamic Delta Hedging"

        ],

        horizontal=True

    )

    research_option = st.selectbox(

        "Research Option Type",

        ["Call", "Put"],

        key="research_option"

    ).lower()


    # ========================================================
    # 37. MONTE CARLO VARIANCE REDUCTION
    # ========================================================

    if research_type == "Monte Carlo Variance Reduction":

        st.write("### Variance Reduction Techniques")

        st.caption(

            "Comparison of Standard Monte Carlo, Antithetic "
            "Variates and Control Variates using equal "
            "payoff evaluation budgets."

        )

        st.latex(

            r"VR\%=\left(1-\frac{Var(\hat{V}_{reduced})}"
            r"{Var(\hat{V}_{standard})}\right)\times100"

        )

        col1, col2 = st.columns(2)

        research_simulations = col1.selectbox(

            "Simulations per Trial",

            [1000, 5000, 10000, 20000],

            index=2

        )

        research_trials = col2.selectbox(

            "Independent Trials",

            [30, 50, 100, 200],

            index=2

        )


        @st.cache_data
        def variance_reduction_experiment(

            S, K, T, r, sigma, q,

            option_type,

            simulations,

            trials,

            seed=42

        ):

            rng = np.random.default_rng(seed)

            benchmark = black_scholes(

                S, K, T, r, sigma, q, option_type

            )

            standard_results = []

            antithetic_results = []

            control_results = []

            discount = np.exp(-r * T)

            expected_control = S * np.exp(-q * T)


            def calculate_payoff(Z):

                terminal = S * np.exp(

                    (r - q - 0.5 * sigma**2) * T

                    + sigma * np.sqrt(T) * Z

                )

                if option_type == "call":

                    payoff = np.maximum(

                        terminal - K, 0

                    )

                else:

                    payoff = np.maximum(

                        K - terminal, 0

                    )

                return (

                    discount * payoff,

                    discount * terminal

                )


            for trial in range(trials):

                Z = rng.standard_normal(simulations)

                Y, X = calculate_payoff(Z)


                # Standard Monte Carlo

                standard_price = np.mean(Y)

                standard_results.append(

                    standard_price

                )


                # Antithetic Variates

                half = simulations // 2

                anti_payoff, _ = calculate_payoff(

                    -Z[:half]

                )

                anti_price = np.mean(

                    (Y[:half] + anti_payoff) / 2

                )

                antithetic_results.append(

                    anti_price

                )


                # Control Variates
                # Estimate beta using a separate pilot sample

                pilot_size = simulations // 10

                pilot_X = X[:pilot_size]

                pilot_Y = Y[:pilot_size]

                control_variance = np.var(

                    pilot_X,

                    ddof=1

                )

                if control_variance > 1e-12:

                    beta = (

                        np.cov(

                            pilot_X,

                            pilot_Y,

                            ddof=1

                        )[0, 1]

                        / control_variance

                    )

                else:

                    beta = 0

                adjusted_payoff = (

                    Y[pilot_size:]

                    - beta * (

                        X[pilot_size:] - expected_control

                    )

                )

                control_results.append(

                    np.mean(adjusted_payoff)

                )


            estimates = {

                "Standard Monte Carlo":
                    np.array(standard_results),

                "Antithetic Variates":
                    np.array(antithetic_results),

                "Control Variates":
                    np.array(control_results)

            }

            base_variance = np.var(

                estimates["Standard Monte Carlo"],

                ddof=1

            )

            rows = []

            for method, values in estimates.items():

                estimator_variance = np.var(

                    values,

                    ddof=1

                )

                bias = np.mean(values) - benchmark

                rmse = np.sqrt(

                    np.mean(

                        (values - benchmark)**2

                    )

                )

                variance_reduction = (

                    (1 - estimator_variance / base_variance)

                    * 100

                    if base_variance > 0

                    else np.nan

                )

                rows.append({

                    "Method": method,

                    "Mean Price": np.mean(values),

                    "Bias": bias,

                    "Estimator Variance": estimator_variance,

                    "Estimator SD": np.std(values, ddof=1),

                    "RMSE": rmse,

                    "Variance Reduction (%)":
                        variance_reduction

                })

            return pd.DataFrame(rows), estimates


        variance_df, experiment_estimates = (
            variance_reduction_experiment(

                S, K, T, r, sigma, q,

                research_option,

                research_simulations,

                research_trials

            )
        )

        st.dataframe(

            variance_df.round(6),

            hide_index=True

        )


        # ====================================================
        # 38. VARIANCE REDUCTION VISUALISATION
        # ====================================================

        variance_fig = make_subplots(

            rows=1,

            cols=2,

            subplot_titles=(

                "Root Mean Squared Error",

                "Estimator Variance"

            )

        )

        method_colors = [

            "#636EFA",

            "#00CC96",

            "#FFA15A"

        ]

        for col, metric in [

            (1, "RMSE"),

            (2, "Estimator Variance")

        ]:

            variance_fig.add_trace(

                go.Bar(

                    x=variance_df["Method"],

                    y=variance_df[metric],

                    marker_color=method_colors,

                    text=variance_df[metric].round(5),

                    textposition="outside",

                    showlegend=False

                ),

                row=1,

                col=col

            )

        variance_fig.update_layout(

            template="plotly_dark",

            height=500

        )

        st.plotly_chart(

            variance_fig,

            use_container_width=True

        )


        # ====================================================
        # 39. DISTRIBUTION OF ESTIMATORS
        # ====================================================

        estimator_fig = go.Figure()

        for method, values in experiment_estimates.items():

            estimator_fig.add_trace(

                go.Box(

                    y=values,

                    name=method,

                    boxmean=True

                )

            )

        benchmark = (

            bs_call if research_option == "call"

            else bs_put

        )

        estimator_fig.add_hline(

            y=benchmark,

            line_color="gold",

            line_dash="dash",

            annotation_text="Black-Scholes"

        )

        estimator_fig.update_layout(

            title="Distribution of Monte Carlo Price Estimates",

            template="plotly_dark",

            height=500,

            yaxis_title="Estimated Option Premium"

        )

        st.plotly_chart(

            estimator_fig,

            use_container_width=True

        )

        st.download_button(

            "Download Variance Reduction Results",

            variance_df.to_csv(index=False),

            "variance_reduction_results.csv",

            "text/csv"

        )


    # ========================================================
    # 40. DYNAMIC DELTA HEDGING SIMULATION
    # ========================================================

    else:

        st.write("### Dynamic Delta Hedging Simulation")

        st.caption(

            "Investigating the relationship between hedging "
            "frequency, transaction costs and replication error."

        )

        st.latex(

            r"\Pi_t=-V_t+\Delta_tS_t+B_t"

        )

        col1, col2, col3 = st.columns(3)

        hedging_paths = col1.selectbox(

            "Simulation Paths",

            [1000, 2500, 5000, 10000],

            index=2

        )

        transaction_cost = col2.number_input(

            "Transaction Cost (Basis Points)",

            min_value=0.0,

            max_value=100.0,

            value=2.0,

            step=0.5

        )

        actual_volatility = col3.number_input(

            "Simulated Volatility (%)",

            min_value=0.1,

            value=max(round(sigma * 100, 4), 0.1),

            step=1.0,

            format="%.4f"

        ) / 100


        # ====================================================
        # 41. DELTA HEDGING FUNCTION
        # ====================================================

        @st.cache_data
        def delta_hedging_experiment(

            S, K, T, r,

            pricing_volatility,

            actual_volatility,

            q,

            option_type,

            paths,

            transaction_cost,

            seed=42

        ):

            rng = np.random.default_rng(seed)

            total_steps = 60

            dt = T / total_steps

            Z = rng.standard_normal(

                (total_steps, paths)

            )

            drift = (

                r - q - 0.5 * actual_volatility**2

            ) * dt

            diffusion = (

                actual_volatility * np.sqrt(dt) * Z

            )

            prices = S * np.exp(

                np.cumsum(

                    drift + diffusion,

                    axis=0

                )

            )

            prices = np.vstack([

                np.full((1, paths), S),

                prices

            ])

            initial_premium = black_scholes(

                S, K, T, r,

                pricing_volatility,

                q,

                option_type

            )

            if option_type == "call":

                final_payoff = np.maximum(

                    prices[-1] - K, 0

                )

            else:

                final_payoff = np.maximum(

                    K - prices[-1], 0

                )

            hedge_intervals = [

                0, 1, 2, 4, 6, 12, 20, 30, 60

            ]

            cost_rate = transaction_cost / 10000

            results = []

            pnl_distributions = {}


            for intervals in hedge_intervals:

                cash = np.full(

                    paths,

                    initial_premium,

                    dtype=float

                )

                shares = np.zeros(paths)

                cumulative_cost = np.zeros(paths)


                for i in range(total_steps + 1):

                    current_spot = prices[i]

                    if i > 0:

                        # Interest earned on cash balances

                        cash *= np.exp(r * dt)

                        # Reinvestment of dividend income

                        shares *= np.exp(q * dt)

                        # Financing cost of previous trades

                        cumulative_cost *= np.exp(r * dt)


                    if i == total_steps:

                        # Close the hedge at expiry

                        target_delta = np.zeros(paths)

                    elif (

                        intervals > 0

                        and i % (total_steps // intervals) == 0

                    ):

                        remaining_T = (

                            total_steps - i

                        ) * dt

                        d1 = (

                            np.log(current_spot / K)

                            + (

                                r - q

                                + 0.5 * pricing_volatility**2

                            ) * remaining_T

                        ) / (

                            pricing_volatility

                            * np.sqrt(remaining_T)

                        )

                        if option_type == "call":

                            target_delta = (

                                np.exp(-q * remaining_T)

                                * norm.cdf(d1)

                            )

                        else:

                            target_delta = (

                                np.exp(-q * remaining_T)

                                * (norm.cdf(d1) - 1)

                            )

                    else:

                        continue


                    # Rebalance the hedge

                    change_in_shares = (

                        target_delta - shares

                    )

                    trade_value = (

                        change_in_shares * current_spot

                    )

                    trading_cost = (

                        np.abs(trade_value) * cost_rate

                    )

                    cash -= trade_value

                    cumulative_cost += trading_cost

                    shares = target_delta


                # Terminal hedging P&L

                gross_pnl = cash - final_payoff

                net_pnl = gross_pnl - cumulative_cost

                gross_rmse = np.sqrt(

                    np.mean(gross_pnl**2)

                )

                net_rmse = np.sqrt(

                    np.mean(net_pnl**2)

                )

                pnl_distributions[intervals] = net_pnl

                results.append({

                    "Hedge Intervals": intervals,

                    "Mean Gross P&L": np.mean(gross_pnl),

                    "Mean Net P&L": np.mean(net_pnl),

                    "P&L Volatility": np.std(

                        net_pnl,

                        ddof=1

                    ),

                    "Gross RMSE": gross_rmse,

                    "Net RMSE": net_rmse,

                    "Average Transaction Cost":

                        np.mean(cumulative_cost),

                    "5th Percentile P&L":

                        np.percentile(net_pnl, 5),

                    "95th Percentile P&L":

                        np.percentile(net_pnl, 95)

                })

            return pd.DataFrame(results), pnl_distributions


        hedging_df, pnl_distributions = (

            delta_hedging_experiment(

                S, K, T, r,

                sigma,

                actual_volatility,

                q,

                research_option,

                hedging_paths,

                transaction_cost

            )

        )


        # ====================================================
        # 42. HEDGING RESULTS
        # ====================================================

        st.subheader("Hedging Performance Analysis")

        st.dataframe(

            hedging_df.round(5),

            hide_index=True

        )

        minimum_error_row = hedging_df.loc[

            hedging_df["Net RMSE"].idxmin()

        ]

        unhedged_rmse = hedging_df.loc[

            hedging_df["Hedge Intervals"] == 0,

            "Net RMSE"

        ].iloc[0]

        minimum_rmse = minimum_error_row["Net RMSE"]

        error_reduction = (

            (1 - minimum_rmse / unhedged_rmse) * 100

            if unhedged_rmse > 0

            else np.nan

        )

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Lowest RMSE Intervals",

            int(minimum_error_row["Hedge Intervals"])

        )

        col2.metric(

            "Minimum Net RMSE",

            f"{minimum_rmse:.4f}"

        )

        col3.metric(

            "RMSE Reduction",

            f"{error_reduction:.2f}%"

        )


        # ====================================================
        # 43. HEDGING ERROR VS FREQUENCY
        # ====================================================

        hedging_fig = go.Figure()

        hedging_fig.add_trace(

            go.Scatter(

                x=hedging_df["Hedge Intervals"],

                y=hedging_df["Gross RMSE"],

                mode="lines+markers",

                name="Before Transaction Costs",

                line=dict(

                    color="#00CC96",

                    width=3

                )

            )

        )

        hedging_fig.add_trace(

            go.Scatter(

                x=hedging_df["Hedge Intervals"],

                y=hedging_df["Net RMSE"],

                mode="lines+markers",

                name="After Transaction Costs",

                line=dict(

                    color="#EF553B",

                    width=3

                )

            )

        )

        hedging_fig.update_layout(

            title="Hedging Frequency vs Replication Error",

            template="plotly_dark",

            height=500,

            xaxis_title="Number of Hedging Intervals",

            yaxis_title="Root Mean Squared Error",

            hovermode="x unified"

        )

        st.plotly_chart(

            hedging_fig,

            use_container_width=True

        )


        # ====================================================
        # 44. TRANSACTION COST ANALYSIS
        # ====================================================

        cost_fig = go.Figure()

        cost_fig.add_trace(

            go.Bar(

                x=hedging_df["Hedge Intervals"].astype(str),

                y=hedging_df["Average Transaction Cost"],

                marker_color="#FFA15A",

                text=hedging_df[

                    "Average Transaction Cost"

                ].round(3),

                textposition="outside"

            )

        )

        cost_fig.update_layout(

            title="Transaction Costs vs Hedging Frequency",

            template="plotly_dark",

            height=450,

            xaxis_title="Number of Hedging Intervals",

            yaxis_title="Average Cost"

        )

        st.plotly_chart(

            cost_fig,

            use_container_width=True

        )


        # ====================================================
        # 45. HEDGED VS UNHEDGED P&L DISTRIBUTION
        # ====================================================

        st.subheader("Hedging P&L Distribution")

        selected_hedge = st.selectbox(

            "Select Hedging Intervals",

            [1, 2, 4, 6, 12, 20, 30, 60],

            index=5

        )

        pnl_fig = go.Figure()

        pnl_fig.add_trace(

            go.Histogram(

                x=pnl_distributions[0],

                name="Unhedged",

                marker_color="#EF553B",

                opacity=0.55,

                nbinsx=100,

                histnorm="probability density"

            )

        )

        pnl_fig.add_trace(

            go.Histogram(

                x=pnl_distributions[selected_hedge],

                name="Delta Hedged",

                marker_color="#00CC96",

                opacity=0.70,

                nbinsx=100,

                histnorm="probability density"

            )

        )

        pnl_fig.add_vline(

            x=0,

            line_color="white",

            line_dash="dash"

        )

        pnl_fig.update_layout(

            title="Unhedged vs Delta-Hedged P&L",

            template="plotly_dark",

            height=500,

            barmode="overlay",

            xaxis_title="Terminal P&L",

            yaxis_title="Probability Density"

        )

        st.plotly_chart(

            pnl_fig,

            use_container_width=True

        )

        st.info(

            "The experiment simulates a short European option "
            "with a dynamically rebalanced hedge. Zero intervals "
            "represents an unhedged position. Transaction costs "
            "include initial hedge construction and liquidation. "
            "All results are simulated under risk-neutral dynamics."

        )

        st.download_button(

            "Download Delta Hedging Results",

            hedging_df.to_csv(index=False),

            "delta_hedging_results.csv",

            "text/csv"

        )


# ============================================================
# 46. HISTORICAL VS IMPLIED VOLATILITY ANALYTICS
# ============================================================

with tab4:

    if observed_call > 0 and observed_put > 0:

        try:

            analysis_call_iv = implied_volatility(

                observed_call,

                S, K, T, r, q, "call"

            )

            analysis_put_iv = implied_volatility(

                observed_put,

                S, K, T, r, q, "put"

            )

            st.divider()

            st.subheader("Historical vs Implied Volatility")

            hv_values = [

                data["HV_10D"].iloc[-1],

                data["HV_20D"].iloc[-1],

                data["HV_30D"].iloc[-1],

                data["HV_60D"].iloc[-1]

            ]

            volatility_labels = [

                "10-Day HV",

                "20-Day HV",

                "30-Day HV",

                "60-Day HV",

                "Call IV",

                "Put IV"

            ]

            volatility_values = [

                value * 100

                for value in hv_values

            ] + [

                analysis_call_iv * 100,

                analysis_put_iv * 100

            ]

            volatility_fig = go.Figure()

            volatility_fig.add_trace(

                go.Bar(

                    x=volatility_labels,

                    y=volatility_values,

                    marker_color=[

                        "#636EFA",

                        "#636EFA",

                        "#636EFA",

                        "#636EFA",

                        "#00CC96",

                        "#EF553B"

                    ],

                    text=[

                        f"{value:.2f}%"

                        for value in volatility_values

                    ],

                    textposition="outside"

                )

            )

            volatility_fig.update_layout(

                title="Historical vs Implied Volatility",

                template="plotly_dark",

                height=450,

                yaxis_title="Annualised Volatility (%)"

            )

            st.plotly_chart(

                volatility_fig,

                use_container_width=True

            )


            # =================================================
            # 47. IV-HV SPREAD ANALYSIS
            # =================================================

            spread_df = pd.DataFrame({

                "Window": [

                    "10-Day",

                    "20-Day",

                    "30-Day",

                    "60-Day"

                ],

                "Historical Volatility (%)": [

                    hv * 100 for hv in hv_values

                ],

                "Call IV-HV Spread (pp)": [

                    (analysis_call_iv - hv) * 100

                    for hv in hv_values

                ],

                "Put IV-HV Spread (pp)": [

                    (analysis_put_iv - hv) * 100

                    for hv in hv_values

                ]

            })

            st.dataframe(

                spread_df.round(4),

                hide_index=True

            )


            # =================================================
            # 48. HISTORICAL VOLATILITY RANK AND PERCENTILE
            # =================================================

            historical_series = data[

                f"HV_{volatility_window}D"

            ].dropna()

            hv_rank = calculate_hv_rank(

                historical_series

            )

            hv_percentile = calculate_hv_percentile(

                historical_series

            )

            col1, col2, col3 = st.columns(3)

            col1.metric(

                "HV Rank",

                f"{hv_rank:.2f}%"

            )

            col2.metric(

                "HV Percentile",

                f"{hv_percentile:.2f}%"

            )

            col3.metric(

                "Call-Put IV Difference",

                f"{(analysis_call_iv - analysis_put_iv) * 100:.2f} pp"

            )

            st.download_button(

                "Download Volatility Comparison",

                spread_df.to_csv(index=False),

                "iv_hv_comparison.csv",

                "text/csv"

            )

        except ValueError as error:

            st.warning(str(error))


# ============================================================
# 49. PROJECT FOOTER
# ============================================================

st.divider()

st.caption(

    "Quantitative Finance Research | "

    "Derivatives Pricing • Numerical Methods • "

    "Stochastic Simulation • Dynamic Hedging"

)

st.caption(

    "Developed by Kushal Dutia | "

    "For educational and quantitative research purposes."

)


## use this to open the web app " /usr/local/bin/python3 -m streamlit run app.py "