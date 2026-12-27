# ============================================================
# OPTIONS PRICING ENGINE & GREEKS ANALYTICS
# PHASE 1: BLACK-SCHOLES-MERTON MODEL
# ============================================================

# ------------------------------------------------------------
# 1. IMPORTING LIBRARIES
# ------------------------------------------------------------

import numpy as np
import pandas as pd
from scipy.stats import norm


# ------------------------------------------------------------
# 2. DEFINING MARKET PARAMETERS
# ------------------------------------------------------------

S = 25000           # Current underlying price
K = 25500           # Strike price
days = 30           # Days remaining until expiry
T = days / 365      # Time to expiry in years
r = 0.065           # Annual risk-free interest rate
sigma = 0.15        # Annualised volatility
q = 0.012           # Continuous dividend yield


# ------------------------------------------------------------
# 3. INPUT VALIDATION
# ------------------------------------------------------------

def validate_inputs(S, K, T, r, sigma, q):

    if not np.all(np.isfinite([S, K, T, r, sigma, q])):
        raise ValueError("All inputs must be finite numbers.")

    if S <= 0:
        raise ValueError("Underlying price must be positive.")

    if K <= 0:
        raise ValueError("Strike price must be positive.")

    if T < 0:
        raise ValueError("Time to expiry cannot be negative.")

    if sigma <= 0:
        raise ValueError("Volatility must be positive.")


# ------------------------------------------------------------
# 4. CALCULATING d1 AND d2
# ------------------------------------------------------------

def calculate_d1_d2(S, K, T, r, sigma, q=0):

    validate_inputs(S, K, T, r, sigma, q)

    if T == 0:
        raise ValueError("d1 and d2 are undefined at expiry.")

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


# ------------------------------------------------------------
# 5. BLACK-SCHOLES-MERTON PRICING FUNCTION
# ------------------------------------------------------------

def black_scholes(S, K, T, r, sigma, q=0, option_type="call"):

    validate_inputs(S, K, T, r, sigma, q)

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be 'call' or 'put'.")

    # Calculate intrinsic value at expiry

    if T == 0:

        if option_type == "call":
            return max(S - K, 0)

        else:
            return max(K - S, 0)

    # Calculate d1 and d2

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

    # European Call Option

    if option_type == "call":

        price = (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    # European Put Option

    else:

        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1)
        )

    return price


# ------------------------------------------------------------
# 6. CALCULATING CALL AND PUT OPTION PRICES
# ------------------------------------------------------------

d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

call_price = black_scholes(
    S, K, T, r, sigma, q, option_type="call"
)

put_price = black_scholes(
    S, K, T, r, sigma, q, option_type="put"
)


# ------------------------------------------------------------
# 7. CALCULATING INTRINSIC AND TIME VALUE
# ------------------------------------------------------------

call_intrinsic = max(S - K, 0)

put_intrinsic = max(K - S, 0)

call_time_value = call_price - call_intrinsic

put_time_value = put_price - put_intrinsic


# ------------------------------------------------------------
# 8. DETERMINING OPTION MONEYNESS
# ------------------------------------------------------------

def option_moneyness(S, K, option_type):

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be 'call' or 'put'.")

    if S == K:
        return "At The Money (ATM)"

    if option_type == "call":

        if S > K:
            return "In The Money (ITM)"

        return "Out of The Money (OTM)"

    else:

        if S < K:
            return "In The Money (ITM)"

        return "Out of The Money (OTM)"


call_moneyness = option_moneyness(S, K, "call")

put_moneyness = option_moneyness(S, K, "put")


# ------------------------------------------------------------
# 9. RISK-NEUTRAL PROBABILITY OF EXPIRING ITM
# ------------------------------------------------------------

call_probability = norm.cdf(d2)

put_probability = norm.cdf(-d2)


# ------------------------------------------------------------
# 10. PUT-CALL PARITY VERIFICATION
# ------------------------------------------------------------

def put_call_parity(S, K, T, r, q, call_price, put_price):

    lhs = call_price - put_price

    rhs = (
        S * np.exp(-q * T)
        - K * np.exp(-r * T)
    )

    difference = abs(lhs - rhs)

    verified = np.isclose(lhs, rhs, atol=1e-8, rtol=0)

    return lhs, rhs, difference, verified


lhs, rhs, difference, verified = put_call_parity(
    S, K, T, r, q, call_price, put_price
)


# ------------------------------------------------------------
# 11. DISPLAYING MARKET PARAMETERS
# ------------------------------------------------------------

print("=" * 65)
print("           BLACK-SCHOLES-MERTON PRICING MODEL")
print("=" * 65)

print("\nMARKET PARAMETERS")
print("-" * 65)

print(f"Underlying Price       : ₹{S:,.2f}")
print(f"Strike Price           : ₹{K:,.2f}")
print(f"Days to Expiry         : {days} days")
print(f"Time to Expiry         : {T:.6f} years")
print(f"Risk-Free Rate         : {r:.2%}")
print(f"Annualised Volatility  : {sigma:.2%}")
print(f"Dividend Yield         : {q:.2%}")


# ------------------------------------------------------------
# 12. DISPLAYING INTERMEDIATE CALCULATIONS
# ------------------------------------------------------------

print("\nINTERMEDIATE CALCULATIONS")
print("-" * 65)

print(f"d1                     : {d1:.6f}")
print(f"d2                     : {d2:.6f}")
print(f"N(d1)                  : {norm.cdf(d1):.6f}")
print(f"N(d2)                  : {norm.cdf(d2):.6f}")
print(f"N(-d1)                 : {norm.cdf(-d1):.6f}")
print(f"N(-d2)                 : {norm.cdf(-d2):.6f}")


# ------------------------------------------------------------
# 13. DISPLAYING OPTION PRICING RESULTS
# ------------------------------------------------------------

print("\nOPTION PRICING RESULTS")
print("-" * 65)

results = pd.DataFrame({

    "Metric": [
        "Theoretical Price",
        "Intrinsic Value",
        "Time Value",
        "Moneyness",
        "Risk-Neutral ITM Probability"
    ],

    "Call Option": [
        f"₹{call_price:,.2f}",
        f"₹{call_intrinsic:,.2f}",
        f"₹{call_time_value:,.2f}",
        call_moneyness,
        f"{call_probability:.2%}"
    ],

    "Put Option": [
        f"₹{put_price:,.2f}",
        f"₹{put_intrinsic:,.2f}",
        f"₹{put_time_value:,.2f}",
        put_moneyness,
        f"{put_probability:.2%}"
    ]

})

results.set_index("Metric", inplace=True)

print(results.to_string())


# ------------------------------------------------------------
# 14. DISPLAYING PUT-CALL PARITY RESULTS
# ------------------------------------------------------------

print("\nPUT-CALL PARITY VERIFICATION")
print("-" * 65)

print(f"Left Hand Side         : {lhs:.6f}")
print(f"Right Hand Side        : {rhs:.6f}")
print(f"Absolute Difference    : {difference:.10f}")

if verified:
    print("Status                 : PASSED")
else:
    print("Status                 : FAILED")

print("=" * 65)

# ============================================================
# PHASE 2: OPTION GREEKS
# ============================================================


# ------------------------------------------------------------
# 15. CALCULATING OPTION GREEKS
# ------------------------------------------------------------

def calculate_greeks(S, K, T, r, sigma, q=0, option_type="call"):

    validate_inputs(S, K, T, r, sigma, q)

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be 'call' or 'put'.")

    if T == 0:
        raise ValueError("Greeks are undefined at expiry in this model.")

    # Calculate d1 and d2

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

    # Common calculations

    pdf_d1 = norm.pdf(d1)

    discount_r = np.exp(-r * T)

    discount_q = np.exp(-q * T)

    # --------------------------------------------------------
    # GAMMA
    # --------------------------------------------------------

    gamma = (
        discount_q * pdf_d1
        / (S * sigma * np.sqrt(T))
    )

    # --------------------------------------------------------
    # VEGA
    # --------------------------------------------------------

    vega = (
        S * discount_q * pdf_d1 * np.sqrt(T)
    ) / 100

    # Common component of Theta

    theta_common = -(
        S * discount_q * pdf_d1 * sigma
    ) / (2 * np.sqrt(T))

    # --------------------------------------------------------
    # CALL OPTION GREEKS
    # --------------------------------------------------------

    if option_type == "call":

        delta = discount_q * norm.cdf(d1)

        theta = (
            theta_common
            - r * K * discount_r * norm.cdf(d2)
            + q * S * discount_q * norm.cdf(d1)
        ) / 365

        rho = (
            K * T * discount_r * norm.cdf(d2)
        ) / 100

    # --------------------------------------------------------
    # PUT OPTION GREEKS
    # --------------------------------------------------------

    else:

        delta = discount_q * (norm.cdf(d1) - 1)

        theta = (
            theta_common
            + r * K * discount_r * norm.cdf(-d2)
            - q * S * discount_q * norm.cdf(-d1)
        ) / 365

        rho = -(
            K * T * discount_r * norm.cdf(-d2)
        ) / 100

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Theta": theta,
        "Vega": vega,
        "Rho": rho
    }


# ------------------------------------------------------------
# 16. CALCULATING CALL AND PUT GREEKS
# ------------------------------------------------------------

call_greeks = calculate_greeks(
    S, K, T, r, sigma, q, option_type="call"
)

put_greeks = calculate_greeks(
    S, K, T, r, sigma, q, option_type="put"
)


# ------------------------------------------------------------
# 17. CREATING GREEKS DATAFRAME
# ------------------------------------------------------------

greeks_df = pd.DataFrame({

    "Call Option": call_greeks,

    "Put Option": put_greeks

})

greeks_df.index.name = "Greeks"


# ------------------------------------------------------------
# 18. DISPLAYING OPTION GREEKS
# ------------------------------------------------------------

print("\n")
print("=" * 65)
print("                     OPTION GREEKS")
print("=" * 65)

print(greeks_df.round(6).to_string())

print("=" * 65)


# ------------------------------------------------------------
# 19. VALIDATING OPTION GREEKS
# ------------------------------------------------------------

print("\nGREEKS VALIDATION")
print("-" * 65)

# Delta Relationship

delta_check = np.isclose(
    call_greeks["Delta"] - put_greeks["Delta"],
    np.exp(-q * T)
)

# Gamma Relationship

gamma_check = np.isclose(
    call_greeks["Gamma"],
    put_greeks["Gamma"]
)

# Vega Relationship

vega_check = np.isclose(
    call_greeks["Vega"],
    put_greeks["Vega"]
)

# Theta Relationship

theta_check = np.isclose(
    call_greeks["Theta"] - put_greeks["Theta"],
    (
        q * S * np.exp(-q * T)
        - r * K * np.exp(-r * T)
    ) / 365
)

# Rho Relationship

rho_check = np.isclose(
    call_greeks["Rho"] - put_greeks["Rho"],
    K * T * np.exp(-r * T) / 100
)

# Display Validation Results

checks = {
    "Delta": delta_check,
    "Gamma": gamma_check,
    "Theta": theta_check,
    "Vega": vega_check,
    "Rho": rho_check
}

for greek, status in checks.items():

    result = "PASSED" if status else "FAILED"

    print(f"{greek:<15} : {result}")

print("-" * 65)

if all(checks.values()):
    print("All Greeks Relationships Verified Successfully")
else:
    print("One or More Greeks Relationships Failed")

print("=" * 65)

# ============================================================
# PHASE 3: NUMERICAL VALIDATION OF OPTION GREEKS
# ============================================================


# ------------------------------------------------------------
# 20. FINITE DIFFERENCE METHOD
# ------------------------------------------------------------

def numerical_greeks(S, K, T, r, sigma, q=0, option_type="call"):

    validate_inputs(S, K, T, r, sigma, q)

    if T <= 0:
        raise ValueError("Time to expiry must be positive.")

    # Define small changes in market parameters

    h_S = S * 0.0001
    h_T = min(0.0001, T / 2)
    h_sigma = min(0.0001, sigma / 2)
    h_r = 0.0001

    # Original option price

    price = black_scholes(
        S, K, T, r, sigma, q, option_type
    )

    # --------------------------------------------------------
    # DELTA AND GAMMA
    # --------------------------------------------------------

    price_up = black_scholes(
        S + h_S, K, T, r, sigma, q, option_type
    )

    price_down = black_scholes(
        S - h_S, K, T, r, sigma, q, option_type
    )

    delta = (price_up - price_down) / (2 * h_S)

    gamma = (
        price_up - 2 * price + price_down
    ) / (h_S**2)

    # --------------------------------------------------------
    # THETA
    # --------------------------------------------------------

    price_time_down = black_scholes(
        S, K, T - h_T, r, sigma, q, option_type
    )

    price_time_up = black_scholes(
        S, K, T + h_T, r, sigma, q, option_type
    )

    theta = (
        price_time_down - price_time_up
    ) / (2 * h_T * 365)

    # --------------------------------------------------------
    # VEGA
    # --------------------------------------------------------

    price_vol_up = black_scholes(
        S, K, T, r, sigma + h_sigma, q, option_type
    )

    price_vol_down = black_scholes(
        S, K, T, r, sigma - h_sigma, q, option_type
    )

    vega = (
        price_vol_up - price_vol_down
    ) / (2 * h_sigma * 100)

    # --------------------------------------------------------
    # RHO
    # --------------------------------------------------------

    price_rate_up = black_scholes(
        S, K, T, r + h_r, sigma, q, option_type
    )

    price_rate_down = black_scholes(
        S, K, T, r - h_r, sigma, q, option_type
    )

    rho = (
        price_rate_up - price_rate_down
    ) / (2 * h_r * 100)

    return {
        "Delta": delta,
        "Gamma": gamma,
        "Theta": theta,
        "Vega": vega,
        "Rho": rho
    }


# ------------------------------------------------------------
# 21. CALCULATING NUMERICAL GREEKS
# ------------------------------------------------------------

numerical_call = numerical_greeks(
    S, K, T, r, sigma, q, option_type="call"
)

numerical_put = numerical_greeks(
    S, K, T, r, sigma, q, option_type="put"
)


# ------------------------------------------------------------
# 22. COMPARING ANALYTICAL AND NUMERICAL GREEKS
# ------------------------------------------------------------

def compare_greeks(analytical, numerical):

    comparison = pd.DataFrame({

        "Analytical": analytical,

        "Numerical": numerical

    })

    comparison.index.name = "Greeks"

    # Calculate absolute error

    comparison["Absolute Error"] = abs(
        comparison["Analytical"]
        - comparison["Numerical"]
    )

    # Calculate percentage error

    comparison["Error (%)"] = (
        comparison["Absolute Error"]
        / comparison["Analytical"].abs().replace(0, np.nan)
    ) * 100

    # Validate using numerical tolerance

    comparison["Status"] = np.where(

        np.isclose(
            comparison["Analytical"],
            comparison["Numerical"],
            rtol=1e-4,
            atol=1e-8
        ),

        "PASSED",
        "FAILED"
    )

    return comparison


# ------------------------------------------------------------
# 23. GENERATING COMPARISON TABLES
# ------------------------------------------------------------

call_comparison = compare_greeks(
    call_greeks,
    numerical_call
)

put_comparison = compare_greeks(
    put_greeks,
    numerical_put
)


# ------------------------------------------------------------
# 24. DISPLAYING VALIDATION RESULTS
# ------------------------------------------------------------

print("\n")
print("=" * 85)
print("                 NUMERICAL VALIDATION OF OPTION GREEKS")
print("=" * 85)

print("\nCALL OPTION - ANALYTICAL VS NUMERICAL")
print("-" * 85)

print(call_comparison.to_string(
    float_format=lambda x: f"{x:.8f}"
))

print("\nPUT OPTION - ANALYTICAL VS NUMERICAL")
print("-" * 85)

print(put_comparison.to_string(
    float_format=lambda x: f"{x:.8f}"
))


# ------------------------------------------------------------
# 25. MODEL VALIDATION SUMMARY
# ------------------------------------------------------------

total_tests = len(call_comparison) + len(put_comparison)

passed_tests = (
    (call_comparison["Status"] == "PASSED").sum()
    + (put_comparison["Status"] == "PASSED").sum()
)

failed_tests = total_tests - passed_tests

success_rate = (passed_tests / total_tests) * 100

print("\n")
print("=" * 85)
print("                         VALIDATION SUMMARY")
print("=" * 85)

print(f"Total Tests Conducted  : {total_tests}")
print(f"Tests Passed           : {passed_tests}")
print(f"Tests Failed           : {failed_tests}")
print(f"Validation Success Rate: {success_rate:.2f}%")

print("-" * 85)

if failed_tests == 0:

    print("All analytical Greeks passed numerical validation.")

else:

    print("Some Greeks require further investigation.")

print("=" * 85)

# ============================================================
# PHASE 4: INTERACTIVE OPTION GREEKS VISUALISATION
# ============================================================

import sys
import importlib.util

print("\n========== ENVIRONMENT CHECK ==========")
print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Plotly location:", importlib.util.find_spec("plotly"))
print("Python paths:", sys.path)
print("=======================================")

import plotly.graph_objects as go
import plotly.io as pio

from plotly.subplots import make_subplots

# Display interactive charts in browser

pio.renderers.default = "browser"


# ------------------------------------------------------------
# 26. DEFINING UNDERLYING PRICE RANGE
# ------------------------------------------------------------

spot_prices = np.linspace(
    S * 0.80,
    S * 1.20,
    300
)


# ------------------------------------------------------------
# 27. CALCULATING OPTION PRICES AND GREEKS
# ------------------------------------------------------------

def generate_greeks_data(spot_prices, K, T, r, sigma, q):

    data = []

    for spot in spot_prices:

        call_price = black_scholes(
            spot, K, T, r, sigma, q, "call"
        )

        put_price = black_scholes(
            spot, K, T, r, sigma, q, "put"
        )

        call_greek = calculate_greeks(
            spot, K, T, r, sigma, q, "call"
        )

        put_greek = calculate_greeks(
            spot, K, T, r, sigma, q, "put"
        )

        data.append({

            "Spot": spot,

            "Call Price": call_price,
            "Put Price": put_price,

            "Call Delta": call_greek["Delta"],
            "Put Delta": put_greek["Delta"],

            "Call Gamma": call_greek["Gamma"],
            "Put Gamma": put_greek["Gamma"],

            "Call Theta": call_greek["Theta"],
            "Put Theta": put_greek["Theta"],

            "Call Vega": call_greek["Vega"],
            "Put Vega": put_greek["Vega"],

            "Call Rho": call_greek["Rho"],
            "Put Rho": put_greek["Rho"]

        })

    return pd.DataFrame(data)


greeks_data = generate_greeks_data(
    spot_prices, K, T, r, sigma, q
)


# ------------------------------------------------------------
# 28. CREATING INTERACTIVE SUBPLOTS
# ------------------------------------------------------------

fig = make_subplots(

    rows=3,
    cols=2,

    subplot_titles=(
        "Option Premium vs Underlying Price",
        "Delta vs Underlying Price",
        "Gamma vs Underlying Price",
        "Theta vs Underlying Price",
        "Vega vs Underlying Price",
        "Rho vs Underlying Price"
    ),

    vertical_spacing=0.10,
    horizontal_spacing=0.10

)


# ------------------------------------------------------------
# 29. DEFINING CHART CONFIGURATION
# ------------------------------------------------------------

charts = [

    ("Price", 1, 1),
    ("Delta", 1, 2),
    ("Gamma", 2, 1),
    ("Theta", 2, 2),
    ("Vega", 3, 1),
    ("Rho", 3, 2)

]

call_color = "#00CC96"
put_color = "#EF553B"


# ------------------------------------------------------------
# 30. PLOTTING CALL AND PUT OPTION CURVES
# ------------------------------------------------------------

for metric, row, col in charts:

    # Call Option

    fig.add_trace(

        go.Scatter(

            x=greeks_data["Spot"],

            y=greeks_data[f"Call {metric}"],

            mode="lines",

            name="Call Option",

            line=dict(
                color=call_color,
                width=3
            ),

            legendgroup="Call",

            showlegend=(metric == "Price"),

            hovertemplate=(
                "Underlying: %{x:,.2f}<br>"
                + metric
                + ": %{y:.6f}<extra>Call</extra>"
            )

        ),

        row=row,
        col=col

    )

    # Put Option

    fig.add_trace(

        go.Scatter(

            x=greeks_data["Spot"],

            y=greeks_data[f"Put {metric}"],

            mode="lines",

            name="Put Option",

            line=dict(
                color=put_color,
                width=3,
                dash="dash"
            ),

            legendgroup="Put",

            showlegend=(metric == "Price"),

            hovertemplate=(
                "Underlying: %{x:,.2f}<br>"
                + metric
                + ": %{y:.6f}<extra>Put</extra>"
            )

        ),

        row=row,
        col=col

    )

    # Strike Price Reference Line

    fig.add_vline(

        x=K,

        line_width=1.5,

        line_dash="dot",

        line_color="gold",

        row=row,
        col=col

    )

    # Current Spot Price Reference Line

    fig.add_vline(

        x=S,

        line_width=1.5,

        line_dash="dash",

        line_color="deepskyblue",

        row=row,
        col=col

    )

    # X-axis Labels

    fig.update_xaxes(

        title_text="Underlying Price",

        row=row,
        col=col

    )

    # Y-axis Labels

    fig.update_yaxes(

        title_text=metric,

        row=row,
        col=col

    )


# ------------------------------------------------------------
# 31. CUSTOMISING DASHBOARD LAYOUT
# ------------------------------------------------------------

fig.update_layout(

    title=dict(

        text=(
            "Options Pricing & Greeks Analytics Dashboard"
            "<br><sup>"
            f"Spot: {S:,.0f} | "
            f"Strike: {K:,.0f} | "
            f"Expiry: {days} Days | "
            f"Volatility: {sigma:.1%} | "
            f"Risk-Free Rate: {r:.1%}"
            "</sup>"
        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=1250,

    hovermode="x unified",

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=1.02,

        xanchor="center",

        x=0.5

    ),

    margin=dict(

        l=70,
        r=50,
        t=160,
        b=70

    ),

    font=dict(

        family="Arial",

        size=13

    )

)


# ------------------------------------------------------------
# 32. DISPLAYING INTERACTIVE DASHBOARD
# ------------------------------------------------------------

fig.show(
    config={
        "displaylogo": False,
        "scrollZoom": True,
        "responsive": True
    }
)


# ------------------------------------------------------------
# 33. SAVING DASHBOARD AS HTML
# ------------------------------------------------------------

fig.write_html(
    "options_greeks_dashboard.html"
)

print("\nInteractive Greeks Dashboard Generated Successfully.")

print("File saved as options_greeks_dashboard.html")

# ============================================================
# PHASE 5: INTERACTIVE OPTION PRICING HEATMAPS
# ============================================================


# ------------------------------------------------------------
# 34. DEFINING PRICE AND VOLATILITY RANGES
# ------------------------------------------------------------

spot_range = np.linspace(
    S * 0.90,
    S * 1.10,
    51
)

volatility_range = np.linspace(
    0.05,
    0.50,
    46
)


# ------------------------------------------------------------
# 35. GENERATING OPTION PRICING MATRICES
# ------------------------------------------------------------

def generate_heatmap_data(spot_range, volatility_range,
                          K, T, r, q, option_type):

    price_matrix = np.zeros(
        (len(volatility_range), len(spot_range))
    )

    for i, vol in enumerate(volatility_range):

        for j, spot in enumerate(spot_range):

            price_matrix[i, j] = black_scholes(
                spot,
                K,
                T,
                r,
                vol,
                q,
                option_type
            )

    return price_matrix


# Generate Call Option Matrix

call_matrix = generate_heatmap_data(
    spot_range,
    volatility_range,
    K,
    T,
    r,
    q,
    "call"
)


# Generate Put Option Matrix

put_matrix = generate_heatmap_data(
    spot_range,
    volatility_range,
    K,
    T,
    r,
    q,
    "put"
)


# ------------------------------------------------------------
# 36. CREATING HEATMAP SUBPLOTS
# ------------------------------------------------------------

heatmap_fig = make_subplots(

    rows=1,
    cols=2,

    subplot_titles=(
        "Call Option Pricing Heatmap",
        "Put Option Pricing Heatmap"
    ),

    horizontal_spacing=0.16

)


# ------------------------------------------------------------
# 37. CALL OPTION HEATMAP
# ------------------------------------------------------------

heatmap_fig.add_trace(

    go.Heatmap(

        x=spot_range,

        y=volatility_range * 100,

        z=call_matrix,

        colorscale="Viridis",

        colorbar=dict(

            title="Call Price",

            x=0.43,

            thickness=15,

            len=0.90

        ),

        hovertemplate=(

            "Underlying Price: ₹%{x:,.0f}<br>"
            "Volatility: %{y:.1f}%<br>"
            "Call Premium: ₹%{z:,.2f}"

            "<extra></extra>"

        )

    ),

    row=1,
    col=1

)


# ------------------------------------------------------------
# 38. PUT OPTION HEATMAP
# ------------------------------------------------------------

heatmap_fig.add_trace(

    go.Heatmap(

        x=spot_range,

        y=volatility_range * 100,

        z=put_matrix,

        colorscale="Plasma",

        colorbar=dict(

            title="Put Price",

            x=1.02,

            thickness=15,

            len=0.90

        ),

        hovertemplate=(

            "Underlying Price: ₹%{x:,.0f}<br>"
            "Volatility: %{y:.1f}%<br>"
            "Put Premium: ₹%{z:,.2f}"

            "<extra></extra>"

        )

    ),

    row=1,
    col=2

)


# ------------------------------------------------------------
# 39. ADDING REFERENCE LINES
# ------------------------------------------------------------

for col in [1, 2]:

    # Current Underlying Price

    heatmap_fig.add_vline(

        x=S,

        line_width=2,

        line_dash="dash",

        line_color="white",

        row=1,
        col=col

    )

    # Strike Price

    heatmap_fig.add_vline(

        x=K,

        line_width=2,

        line_dash="dot",

        line_color="gold",

        row=1,
        col=col

    )

    # Current Volatility

    heatmap_fig.add_hline(

        y=sigma * 100,

        line_width=2,

        line_dash="dash",

        line_color="cyan",

        row=1,
        col=col

    )


# ------------------------------------------------------------
# 40. ADDING CURRENT MARKET POSITION
# ------------------------------------------------------------

for col in [1, 2]:

    heatmap_fig.add_trace(

        go.Scatter(

            x=[S],

            y=[sigma * 100],

            mode="markers",

            marker=dict(

                size=13,

                color="red",

                symbol="diamond",

                line=dict(
                    color="white",
                    width=2
                )

            ),

            name="Current Market Position",

            showlegend=(col == 1),

            hovertemplate=(

                "Current Spot: ₹%{x:,.0f}<br>"
                "Current Volatility: %{y:.1f}%"

                "<extra></extra>"

            )

        ),

        row=1,
        col=col

    )


# ------------------------------------------------------------
# 41. CUSTOMISING AXES
# ------------------------------------------------------------

for col in [1, 2]:

    heatmap_fig.update_xaxes(

        title_text="Underlying Price (₹)",

        tickformat=",.0f",

        row=1,
        col=col

    )

    heatmap_fig.update_yaxes(

        title_text="Annualised Volatility (%)",

        ticksuffix="%",

        row=1,
        col=col

    )


# ------------------------------------------------------------
# 42. CUSTOMISING HEATMAP LAYOUT
# ------------------------------------------------------------

heatmap_fig.update_layout(

    title=dict(

        text=(

            "Option Pricing Sensitivity Analysis"

            "<br><sup>"

            f"Spot: {S:,.0f} | "

            f"Strike: {K:,.0f} | "

            f"Expiry: {days} Days | "

            f"Volatility: {sigma:.1%} | "

            f"Risk-Free Rate: {r:.1%}"

            "</sup>"

        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=700,

    font=dict(

        family="Arial",

        size=13

    ),

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=-0.23,

        xanchor="center",

        x=0.5

    ),

    margin=dict(

        l=80,
        r=120,
        t=130,
        b=130

    )

)


# ------------------------------------------------------------
# 43. DISPLAYING INTERACTIVE HEATMAPS
# ------------------------------------------------------------

heatmap_fig.show(

    config={

        "displaylogo": False,

        "scrollZoom": True,

        "responsive": True

    }

)


# ------------------------------------------------------------
# 44. SAVING HEATMAPS AS HTML
# ------------------------------------------------------------

heatmap_fig.write_html(
    "options_pricing_heatmaps.html"
)

print("\nOption Pricing Heatmaps Generated Successfully.")

print("File saved as options_pricing_heatmaps.html")


# ------------------------------------------------------------
# 45. HEATMAP CALCULATION SUMMARY
# ------------------------------------------------------------

print("\n")
print("=" * 65)
print("             OPTION PRICING SENSITIVITY SUMMARY")
print("=" * 65)

print(f"Minimum Spot Price      : ₹{spot_range.min():,.2f}")
print(f"Maximum Spot Price      : ₹{spot_range.max():,.2f}")

print(f"Minimum Volatility      : {volatility_range.min():.2%}")
print(f"Maximum Volatility      : {volatility_range.max():.2%}")

print("-" * 65)

print(f"Minimum Call Premium    : ₹{call_matrix.min():,.2f}")
print(f"Maximum Call Premium    : ₹{call_matrix.max():,.2f}")

print(f"Minimum Put Premium     : ₹{put_matrix.min():,.2f}")
print(f"Maximum Put Premium     : ₹{put_matrix.max():,.2f}")

print("-" * 65)

print(f"Total Spot Prices       : {len(spot_range)}")
print(f"Total Volatility Levels : {len(volatility_range)}")

print(f"Call Scenarios          : {call_matrix.size}")
print(f"Put Scenarios           : {put_matrix.size}")

print(f"Total Calculations      : "
      f"{call_matrix.size + put_matrix.size}")

print("=" * 65)

# ============================================================
# PHASE 6: BINOMIAL TREE OPTION PRICING MODEL
# ============================================================


# ------------------------------------------------------------
# 46. COX-ROSS-RUBINSTEIN BINOMIAL TREE MODEL
# ------------------------------------------------------------

def binomial_tree(S, K, T, r, sigma, q=0,
                  N=100, option_type="call",
                  exercise_type="european"):

    validate_inputs(S, K, T, r, sigma, q)

    option_type = option_type.lower()
    exercise_type = exercise_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Invalid option type.")

    if exercise_type not in ["european", "american"]:
        raise ValueError("Invalid exercise type.")

    if not isinstance(N, int) or N <= 0:
        raise ValueError("N must be a positive integer.")

    # Option value at expiry

    if T == 0:

        if option_type == "call":
            return max(S - K, 0)

        return max(K - S, 0)

    # Time interval

    dt = T / N

    # Up and down movement factors

    u = np.exp(sigma * np.sqrt(dt))

    d = 1 / u

    # Risk-neutral probability

    p = (np.exp((r - q) * dt) - d) / (u - d)

    if not 0 <= p <= 1:
        raise ValueError(
            "Invalid probability. Increase the number of steps."
        )

    # Discount factor

    discount = np.exp(-r * dt)

    # Terminal underlying prices

    j = np.arange(N + 1)

    stock_prices = S * (u ** j) * (d ** (N - j))

    # Terminal option payoff

    if option_type == "call":

        option_values = np.maximum(
            stock_prices - K, 0
        )

    else:

        option_values = np.maximum(
            K - stock_prices, 0
        )

    # Backward induction

    for i in range(N - 1, -1, -1):

        option_values = discount * (

            p * option_values[1:]

            + (1 - p) * option_values[:-1]

        )

        # Early exercise for American options

        if exercise_type == "american":

            j = np.arange(i + 1)

            stock_prices = S * (u ** j) * (d ** (i - j))

            if option_type == "call":

                exercise_value = np.maximum(
                    stock_prices - K, 0
                )

            else:

                exercise_value = np.maximum(
                    K - stock_prices, 0
                )

            option_values = np.maximum(
                option_values,
                exercise_value
            )

    return float(option_values[0])


# ------------------------------------------------------------
# 47. DEFINING NUMBER OF STEPS
# ------------------------------------------------------------

N = 500


# ------------------------------------------------------------
# 48. EUROPEAN OPTION PRICING
# ------------------------------------------------------------

binomial_call = binomial_tree(
    S, K, T, r, sigma, q,
    N=N,
    option_type="call",
    exercise_type="european"
)

binomial_put = binomial_tree(
    S, K, T, r, sigma, q,
    N=N,
    option_type="put",
    exercise_type="european"
)


# ------------------------------------------------------------
# 49. AMERICAN OPTION PRICING
# ------------------------------------------------------------

american_call = binomial_tree(
    S, K, T, r, sigma, q,
    N=N,
    option_type="call",
    exercise_type="american"
)

american_put = binomial_tree(
    S, K, T, r, sigma, q,
    N=N,
    option_type="put",
    exercise_type="american"
)


# ------------------------------------------------------------
# 50. COMPARING PRICING MODELS
# ------------------------------------------------------------

model_comparison = pd.DataFrame({

    "Pricing Model": [

        "Black-Scholes European",
        "Binomial European",
        "Binomial American"

    ],

    "Call Price": [

        call_price,
        binomial_call,
        american_call

    ],

    "Put Price": [

        put_price,
        binomial_put,
        american_put

    ]

})

model_comparison.set_index(
    "Pricing Model",
    inplace=True
)

print("\n")
print("=" * 70)
print("                BINOMIAL TREE PRICING MODEL")
print("=" * 70)

print(f"Number of Steps: {N}")

print("\nOPTION PRICING COMPARISON")
print("-" * 70)

print(model_comparison.round(6).to_string())


# ------------------------------------------------------------
# 51. CALCULATING PRICING ERRORS
# ------------------------------------------------------------

call_error = abs(
    binomial_call - call_price
)

put_error = abs(
    binomial_put - put_price
)

call_error_pct = (
    call_error / call_price
) * 100 if call_price > 0 else np.nan

put_error_pct = (
    put_error / put_price
) * 100 if put_price > 0 else np.nan

print("\nEUROPEAN OPTION PRICING ERROR")
print("-" * 70)

print(f"Call Absolute Error     : {call_error:.6f}")
print(f"Put Absolute Error      : {put_error:.6f}")

print(f"Call Percentage Error   : {call_error_pct:.6f}%")
print(f"Put Percentage Error    : {put_error_pct:.6f}%")


# ------------------------------------------------------------
# 52. EARLY EXERCISE PREMIUM
# ------------------------------------------------------------

call_early_exercise = american_call - binomial_call

put_early_exercise = american_put - binomial_put

print("\nEARLY EXERCISE PREMIUM")
print("-" * 70)

print(f"Call Early Exercise Premium: {call_early_exercise:.6f}")

print(f"Put Early Exercise Premium : {put_early_exercise:.6f}")


# ------------------------------------------------------------
# 53. VALIDATING AMERICAN OPTION PRICES
# ------------------------------------------------------------

print("\nMODEL VALIDATION")
print("-" * 70)

tolerance = 1e-8

if american_call >= binomial_call - tolerance:

    print("American Call >= European Call : PASSED")

else:

    print("American Call >= European Call : FAILED")


if american_put >= binomial_put - tolerance:

    print("American Put >= European Put   : PASSED")

else:

    print("American Put >= European Put   : FAILED")

print("=" * 70)

# ------------------------------------------------------------
# 54. BINOMIAL TREE CONVERGENCE ANALYSIS
# ------------------------------------------------------------

steps_list = [
    5, 10, 20, 30, 50,
    75, 100, 150, 200,
    300, 500, 750, 1000
]

convergence_data = []

for steps in steps_list:

    tree_call = binomial_tree(
        S, K, T, r, sigma, q,
        N=steps,
        option_type="call"
    )

    tree_put = binomial_tree(
        S, K, T, r, sigma, q,
        N=steps,
        option_type="put"
    )

    convergence_data.append({

        "Steps": steps,

        "Call Price": tree_call,

        "Put Price": tree_put,

        "Call Error": abs(tree_call - call_price),

        "Put Error": abs(tree_put - put_price)

    })


convergence_df = pd.DataFrame(convergence_data)

print("\nBINOMIAL TREE CONVERGENCE ANALYSIS")
print("-" * 80)

print(
    convergence_df.round(6).to_string(index=False)
)


# ------------------------------------------------------------
# 55. INTERACTIVE CONVERGENCE VISUALISATION
# ------------------------------------------------------------

convergence_fig = make_subplots(

    rows=1,
    cols=2,

    subplot_titles=(

        "European Call Price Convergence",
        "European Put Price Convergence"

    ),

    horizontal_spacing=0.12

)


# Call Option Convergence

convergence_fig.add_trace(

    go.Scatter(

        x=convergence_df["Steps"],

        y=convergence_df["Call Price"],

        mode="lines+markers",

        name="Binomial Call",

        line=dict(
            color="#00CC96",
            width=3
        )

    ),

    row=1,
    col=1

)


# Put Option Convergence

convergence_fig.add_trace(

    go.Scatter(

        x=convergence_df["Steps"],

        y=convergence_df["Put Price"],

        mode="lines+markers",

        name="Binomial Put",

        line=dict(
            color="#EF553B",
            width=3
        )

    ),

    row=1,
    col=2

)


# Black-Scholes Reference Lines

convergence_fig.add_hline(

    y=call_price,

    line_dash="dash",

    line_color="gold",

    annotation_text="Black-Scholes",

    row=1,
    col=1

)

convergence_fig.add_hline(

    y=put_price,

    line_dash="dash",

    line_color="gold",

    annotation_text="Black-Scholes",

    row=1,
    col=2

)


# Customising Axes

for col in [1, 2]:

    convergence_fig.update_xaxes(

        title_text="Number of Steps",

        row=1,
        col=col

    )

    convergence_fig.update_yaxes(

        title_text="Option Premium",

        row=1,
        col=col

    )


# Dashboard Layout

convergence_fig.update_layout(

    title=dict(

        text="Binomial Tree Convergence Analysis",

        x=0.5

    ),

    template="plotly_dark",

    height=600,

    hovermode="x unified"

)


# Display and Save

convergence_fig.show()

convergence_fig.write_html(
    "binomial_convergence.html"
)

print("\nBinomial Convergence Chart Generated Successfully.")

# ============================================================
# PHASE 7: MONTE CARLO OPTION PRICING MODEL
# ============================================================


# ------------------------------------------------------------
# 56. MONTE CARLO PRICING FUNCTION
# ------------------------------------------------------------

def monte_carlo_pricing(S, K, T, r, sigma, q=0,
                        simulations=100000,
                        option_type="call",
                        seed=42):

    validate_inputs(S, K, T, r, sigma, q)

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Invalid option type.")

    if not isinstance(simulations, int) or simulations < 4:
        raise ValueError("At least 4 simulations are required.")

    if simulations % 2 != 0:
        raise ValueError("Simulations must be even.")

    # Random number generator

    rng = np.random.default_rng(seed)

    # Antithetic variates

    Z = rng.standard_normal(simulations // 2)

    # Risk-neutral drift and diffusion

    drift = (r - q - 0.5 * sigma**2) * T

    diffusion = sigma * np.sqrt(T)

    # Simulated terminal prices

    ST_positive = S * np.exp(
        drift + diffusion * Z
    )

    ST_negative = S * np.exp(
        drift - diffusion * Z
    )

    # Calculate option payoffs

    if option_type == "call":

        payoff_positive = np.maximum(
            ST_positive - K, 0
        )

        payoff_negative = np.maximum(
            ST_negative - K, 0
        )

    else:

        payoff_positive = np.maximum(
            K - ST_positive, 0
        )

        payoff_negative = np.maximum(
            K - ST_negative, 0
        )

    # Average antithetic payoff pairs

    paired_payoffs = (
        payoff_positive + payoff_negative
    ) / 2

    # Discount payoffs to present value

    discounted_payoffs = (
        np.exp(-r * T) * paired_payoffs
    )

    # Monte Carlo option price

    option_price = np.mean(discounted_payoffs)

    # Standard error using independent pairs

    standard_error = (
        np.std(discounted_payoffs, ddof=1)
        / np.sqrt(len(discounted_payoffs))
    )

    # 95% confidence interval

    lower_bound = option_price - 1.96 * standard_error

    upper_bound = option_price + 1.96 * standard_error

    # Combine terminal prices

    terminal_prices = np.concatenate(
        [ST_positive, ST_negative]
    )

    return {

        "Price": option_price,
        "Standard Error": standard_error,
        "Lower CI": lower_bound,
        "Upper CI": upper_bound,
        "Terminal Prices": terminal_prices

    }


# ------------------------------------------------------------
# 57. DEFINING SIMULATION PARAMETERS
# ------------------------------------------------------------

num_simulations = 100000

random_seed = 42


# ------------------------------------------------------------
# 58. CALCULATING MONTE CARLO OPTION PRICES
# ------------------------------------------------------------

mc_call = monte_carlo_pricing(
    S, K, T, r, sigma, q,
    simulations=num_simulations,
    option_type="call",
    seed=random_seed
)

mc_put = monte_carlo_pricing(
    S, K, T, r, sigma, q,
    simulations=num_simulations,
    option_type="put",
    seed=random_seed
)


# ------------------------------------------------------------
# 59. MONTE CARLO PRICING RESULTS
# ------------------------------------------------------------

mc_results = pd.DataFrame({

    "Metric": [

        "Monte Carlo Price",
        "Black-Scholes Price",
        "Standard Error",
        "95% CI Lower Bound",
        "95% CI Upper Bound",
        "Absolute Pricing Error"

    ],

    "Call Option": [

        mc_call["Price"],
        call_price,
        mc_call["Standard Error"],
        mc_call["Lower CI"],
        mc_call["Upper CI"],
        abs(mc_call["Price"] - call_price)

    ],

    "Put Option": [

        mc_put["Price"],
        put_price,
        mc_put["Standard Error"],
        mc_put["Lower CI"],
        mc_put["Upper CI"],
        abs(mc_put["Price"] - put_price)

    ]

})

mc_results.set_index("Metric", inplace=True)

print("\n")
print("=" * 75)
print("                 MONTE CARLO OPTION PRICING")
print("=" * 75)

print(f"Number of Simulations : {num_simulations:,}")
print(f"Random Seed           : {random_seed}")
print("Variance Reduction    : Antithetic Variates")

print("-" * 75)

print(mc_results.round(6).to_string())


# ------------------------------------------------------------
# 60. CONFIDENCE INTERVAL CHECK
# ------------------------------------------------------------

call_ci_check = (
    mc_call["Lower CI"]
    <= call_price
    <= mc_call["Upper CI"]
)

put_ci_check = (
    mc_put["Lower CI"]
    <= put_price
    <= mc_put["Upper CI"]
)

print("\nCONFIDENCE INTERVAL CHECK")
print("-" * 75)

print(
    "Black-Scholes Call within 95% CI:",
    call_ci_check
)

print(
    "Black-Scholes Put within 95% CI:",
    put_ci_check
)

print("=" * 75)


# ------------------------------------------------------------
# 61. GEOMETRIC BROWNIAN MOTION PRICE PATHS
# ------------------------------------------------------------

def simulate_price_paths(S, T, r, sigma, q=0,
                         paths=100,
                         steps=100,
                         seed=42):

    if S <= 0 or T < 0 or sigma <= 0:
        raise ValueError("Invalid market parameters.")

    if paths <= 0 or steps <= 0:
        raise ValueError("Paths and steps must be positive.")

    rng = np.random.default_rng(seed)

    dt = T / steps

    Z = rng.standard_normal((steps, paths))

    drift = (r - q - 0.5 * sigma**2) * dt

    diffusion = sigma * np.sqrt(dt) * Z

    log_returns = drift + diffusion

    cumulative_returns = np.cumsum(
        log_returns,
        axis=0
    )

    simulated_prices = S * np.exp(
        cumulative_returns
    )

    initial_prices = np.full(
        (1, paths), S
    )

    simulated_prices = np.vstack(
        [initial_prices, simulated_prices]
    )

    return simulated_prices


# ------------------------------------------------------------
# 62. GENERATING PRICE PATHS
# ------------------------------------------------------------

price_paths = simulate_price_paths(
    S, T, r, sigma, q,
    paths=100,
    steps=100,
    seed=random_seed
)

time_axis = np.linspace(
    0, T * 365, price_paths.shape[0]
)


# ------------------------------------------------------------
# 63. INTERACTIVE MONTE CARLO PRICE PATHS
# ------------------------------------------------------------

paths_fig = go.Figure()

for i in range(price_paths.shape[1]):

    paths_fig.add_trace(

        go.Scatter(

            x=time_axis,
            y=price_paths[:, i],

            mode="lines",

            line=dict(width=1),

            opacity=0.45,

            showlegend=False,

            hoverinfo="skip"

        )

    )


# Average simulated price path

paths_fig.add_trace(

    go.Scatter(

        x=time_axis,

        y=np.mean(price_paths, axis=1),

        mode="lines",

        name="Average Simulated Price",

        line=dict(
            color="white",
            width=4
        )

    )

)


# Strike price reference

paths_fig.add_hline(

    y=K,

    line_dash="dash",

    line_color="gold",

    annotation_text="Strike Price"

)


# Current underlying price reference

paths_fig.add_hline(

    y=S,

    line_dash="dot",

    line_color="cyan",

    annotation_text="Current Spot"

)


# Customising layout

paths_fig.update_layout(

    title=dict(

        text=(
            "Monte Carlo Simulation - Geometric Brownian Motion"
            "<br><sup>"
            f"100 Price Paths | "
            f"Spot: {S:,.0f} | "
            f"Expiry: {days} Days | "
            f"Volatility: {sigma:.1%}"
            "</sup>"
        ),

        x=0.5

    ),

    template="plotly_dark",

    height=650,

    xaxis_title="Days",

    yaxis_title="Underlying Price (₹)",

    hovermode="x unified"

)

paths_fig.show()

paths_fig.write_html(
    "monte_carlo_price_paths.html"
)

print("\nMonte Carlo Price Paths Generated Successfully.")


# ------------------------------------------------------------
# 64. MONTE CARLO CONVERGENCE ANALYSIS
# ------------------------------------------------------------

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

mc_convergence_data = []

for n in simulation_counts:

    result_call = monte_carlo_pricing(
        S, K, T, r, sigma, q,
        simulations=n,
        option_type="call",
        seed=random_seed
    )

    result_put = monte_carlo_pricing(
        S, K, T, r, sigma, q,
        simulations=n,
        option_type="put",
        seed=random_seed
    )

    mc_convergence_data.append({

        "Simulations": n,

        "Call Price": result_call["Price"],

        "Put Price": result_put["Price"],

        "Call Error": abs(
            result_call["Price"] - call_price
        ),

        "Put Error": abs(
            result_put["Price"] - put_price
        ),

        "Call SE": result_call["Standard Error"],

        "Put SE": result_put["Standard Error"]

    })


mc_convergence_df = pd.DataFrame(
    mc_convergence_data
)

print("\nMONTE CARLO CONVERGENCE ANALYSIS")
print("-" * 95)

print(
    mc_convergence_df.round(6).to_string(index=False)
)


# ------------------------------------------------------------
# 65. INTERACTIVE CONVERGENCE CHART
# ------------------------------------------------------------

mc_fig = make_subplots(

    rows=1,
    cols=2,

    subplot_titles=(

        "Call Option Convergence",
        "Put Option Convergence"

    ),

    horizontal_spacing=0.12

)


for option, benchmark, color, col in [

    ("Call", call_price, "#00CC96", 1),

    ("Put", put_price, "#EF553B", 2)

]:

    mc_fig.add_trace(

        go.Scatter(

            x=mc_convergence_df["Simulations"],

            y=mc_convergence_df[f"{option} Price"],

            mode="lines+markers",

            name=f"Monte Carlo {option}",

            line=dict(
                color=color,
                width=3
            ),

            error_y=dict(

                type="data",

                array=(
                    1.96 * mc_convergence_df[f"{option} SE"]
                ),

                visible=True

            )

        ),

        row=1,
        col=col

    )

    # Black-Scholes reference line

    mc_fig.add_hline(

        y=benchmark,

        line_dash="dash",

        line_color="gold",

        annotation_text="Black-Scholes",

        row=1,
        col=col

    )

    # X-axis

    mc_fig.update_xaxes(

        type="log",

        title_text="Number of Simulations",

        row=1,
        col=col

    )

    # Y-axis

    mc_fig.update_yaxes(

        title_text="Option Premium (₹)",

        row=1,
        col=col

    )


mc_fig.update_layout(

    title=dict(

        text="Monte Carlo Convergence with 95% Confidence Intervals",

        x=0.5

    ),

    template="plotly_dark",

    height=600

)

mc_fig.show()

mc_fig.write_html(
    "monte_carlo_convergence.html"
)

print("\nMonte Carlo Convergence Chart Generated Successfully.")


# ------------------------------------------------------------
# 66. DISTRIBUTION OF SIMULATED TERMINAL PRICES
# ------------------------------------------------------------

terminal_prices = mc_call["Terminal Prices"]

terminal_fig = go.Figure()

terminal_fig.add_trace(

    go.Histogram(

        x=terminal_prices,

        nbinsx=100,

        marker_color="#00CC96",

        opacity=0.80,

        name="Terminal Price Distribution"

    )

)


# Current Spot Price

terminal_fig.add_vline(

    x=S,

    line_dash="dash",

    line_color="cyan",

    line_width=2,

    annotation_text="Current Spot"

)


# Strike Price

terminal_fig.add_vline(

    x=K,

    line_dash="dash",

    line_color="gold",

    line_width=2,

    annotation_text="Strike Price"

)


# Mean Terminal Price

terminal_fig.add_vline(

    x=np.mean(terminal_prices),

    line_dash="dot",

    line_color="white",

    line_width=2,

    annotation_text="Mean Terminal Price",

    annotation_position="bottom right"

)


terminal_fig.update_layout(

    title=dict(

        text=(
            "Distribution of Simulated Terminal Prices"
            "<br><sup>"
            f"{num_simulations:,} Simulations | "
            f"Expiry: {days} Days"
            "</sup>"
        ),

        x=0.5

    ),

    template="plotly_dark",

    height=600,

    xaxis_title="Terminal Underlying Price (₹)",

    yaxis_title="Frequency",

    bargap=0.05

)

terminal_fig.show()

terminal_fig.write_html(
    "monte_carlo_distribution.html"
)

print("\nTerminal Price Distribution Generated Successfully.")


# ------------------------------------------------------------
# 67. MONTE CARLO STATISTICAL SUMMARY
# ------------------------------------------------------------

print("\n")
print("=" * 75)
print("              MONTE CARLO STATISTICAL SUMMARY")
print("=" * 75)

print(f"Total Simulations         : {num_simulations:,}")

print(f"Current Spot Price        : ₹{S:,.2f}")

print(f"Strike Price              : ₹{K:,.2f}")

print(f"Mean Terminal Price       : ₹{np.mean(terminal_prices):,.2f}")

print(f"Median Terminal Price     : ₹{np.median(terminal_prices):,.2f}")

print(f"Standard Deviation        : ₹{np.std(terminal_prices):,.2f}")

print(f"Minimum Terminal Price    : ₹{np.min(terminal_prices):,.2f}")

print(f"Maximum Terminal Price    : ₹{np.max(terminal_prices):,.2f}")

print("-" * 75)

print(f"5th Percentile            : ₹{np.percentile(terminal_prices, 5):,.2f}")

print(f"25th Percentile           : ₹{np.percentile(terminal_prices, 25):,.2f}")

print(f"75th Percentile           : ₹{np.percentile(terminal_prices, 75):,.2f}")

print(f"95th Percentile           : ₹{np.percentile(terminal_prices, 95):,.2f}")

print("-" * 75)


# Risk-neutral probability of expiring ITM

mc_call_probability = np.mean(
    terminal_prices > K
)

mc_put_probability = np.mean(
    terminal_prices < K
)

print(f"Risk-Neutral Call ITM Probability : {mc_call_probability:.4%}")

print(f"Risk-Neutral Put ITM Probability  : {mc_put_probability:.4%}")

print("=" * 75)


# ------------------------------------------------------------
# 68. COMPARING ALL THREE PRICING MODELS
# ------------------------------------------------------------

final_model_comparison = pd.DataFrame({

    "Pricing Model": [

        "Black-Scholes-Merton",
        "Binomial Tree (European)",
        "Monte Carlo Simulation"

    ],

    "Call Price": [

        call_price,
        binomial_call,
        mc_call["Price"]

    ],

    "Put Price": [

        put_price,
        binomial_put,
        mc_put["Price"]

    ],

    "Call Absolute Error": [

        0,
        abs(binomial_call - call_price),
        abs(mc_call["Price"] - call_price)

    ],

    "Put Absolute Error": [

        0,
        abs(binomial_put - put_price),
        abs(mc_put["Price"] - put_price)

    ]

})

final_model_comparison.set_index(
    "Pricing Model",
    inplace=True
)

print("\n")
print("=" * 95)
print("                     MULTI-MODEL PRICING COMPARISON")
print("=" * 95)

print(
    final_model_comparison.round(6).to_string()
)

print("=" * 95)

print("\nPHASE 7 COMPLETED SUCCESSFULLY")

# ============================================================
# PHASE 8: IMPLIED VOLATILITY CALCULATOR
# ============================================================

from scipy.optimize import brentq


# ------------------------------------------------------------
# 69. IMPLIED VOLATILITY FUNCTION
# ------------------------------------------------------------

def implied_volatility(market_price, S, K, T, r,
                       q=0, option_type="call"):

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    if not np.all(np.isfinite(
        [market_price, S, K, T, r, q]
    )):
        raise ValueError("All inputs must be finite.")

    if S <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")

    if T <= 0:
        raise ValueError("Time to expiry must be positive.")

    if market_price <= 0:
        raise ValueError("Market premium must be positive.")

    # Discounted spot and strike

    discounted_spot = S * np.exp(-q * T)

    discounted_strike = K * np.exp(-r * T)

    # European option no-arbitrage bounds

    if option_type == "call":

        lower_bound = max(
            discounted_spot - discounted_strike, 0
        )

        upper_bound = discounted_spot

    else:

        lower_bound = max(
            discounted_strike - discounted_spot, 0
        )

        upper_bound = discounted_strike

    # Validate market price

    if not lower_bound < market_price < upper_bound:

        raise ValueError(
            f"Market premium must lie between "
            f"{lower_bound:.4f} and {upper_bound:.4f} "
            f"for a finite positive implied volatility."
        )

    # Define objective function

    def objective_function(volatility):

        theoretical_price = black_scholes(
            S, K, T, r,
            volatility, q,
            option_type
        )

        return theoretical_price - market_price

    # Define volatility search interval

    lower_vol = 1e-8

    upper_vol = 1.0

    # Expand upper limit if required

    while (
        objective_function(upper_vol) < 0
        and upper_vol < 16
    ):

        upper_vol *= 2

    if objective_function(upper_vol) < 0:

        raise ValueError(
            "Unable to bracket implied volatility."
        )

    # Brent's root-finding method

    iv = brentq(

        objective_function,

        lower_vol,

        upper_vol,

        xtol=1e-12,

        maxiter=200

    )

    return iv


# ------------------------------------------------------------
# 70. DEFINING HYPOTHETICAL MARKET PREMIUMS
# ------------------------------------------------------------

market_call_price = 300.00

market_put_price = 690.00


# ------------------------------------------------------------
# 71. CALCULATING IMPLIED VOLATILITY
# ------------------------------------------------------------

call_iv = implied_volatility(

    market_call_price,

    S, K, T, r, q,

    option_type="call"

)

put_iv = implied_volatility(

    market_put_price,

    S, K, T, r, q,

    option_type="put"

)


# ------------------------------------------------------------
# 72. REPRICING USING IMPLIED VOLATILITY
# ------------------------------------------------------------

repriced_call = black_scholes(

    S, K, T, r,

    call_iv, q,

    option_type="call"

)

repriced_put = black_scholes(

    S, K, T, r,

    put_iv, q,

    option_type="put"

)


# ------------------------------------------------------------
# 73. IMPLIED VOLATILITY RESULTS
# ------------------------------------------------------------

iv_results = pd.DataFrame({

    "Metric": [

        "Market Premium",
        "Original Model Price",
        "Assumed Volatility (%)",
        "Implied Volatility (%)",
        "Repriced Option Premium",
        "Repricing Error",
        "IV Difference (Percentage Points)"

    ],

    "Call Option": [

        market_call_price,
        call_price,
        sigma * 100,
        call_iv * 100,
        repriced_call,
        abs(repriced_call - market_call_price),
        (call_iv - sigma) * 100

    ],

    "Put Option": [

        market_put_price,
        put_price,
        sigma * 100,
        put_iv * 100,
        repriced_put,
        abs(repriced_put - market_put_price),
        (put_iv - sigma) * 100

    ]

})

iv_results.set_index("Metric", inplace=True)

print("\n")
print("=" * 80)
print("                  IMPLIED VOLATILITY ANALYSIS")
print("=" * 80)

print(iv_results.round(6).to_string())

print("=" * 80)


# ------------------------------------------------------------
# 74. IMPLIED VOLATILITY VALIDATION
# ------------------------------------------------------------

call_iv_check = np.isclose(

    repriced_call,

    market_call_price,

    atol=1e-6,

    rtol=0

)

put_iv_check = np.isclose(

    repriced_put,

    market_put_price,

    atol=1e-6,

    rtol=0

)

print("\nIMPLIED VOLATILITY VALIDATION")
print("-" * 80)

print(
    "Call Repricing Validation:",
    "PASSED" if call_iv_check else "FAILED"
)

print(
    "Put Repricing Validation:",
    "PASSED" if put_iv_check else "FAILED"
)

print("-" * 80)


# ------------------------------------------------------------
# 75. RECOVERING ORIGINAL VOLATILITY
# ------------------------------------------------------------

recovered_call_iv = implied_volatility(

    call_price,

    S, K, T, r, q,

    option_type="call"

)

recovered_put_iv = implied_volatility(

    put_price,

    S, K, T, r, q,

    option_type="put"

)

print("\nVOLATILITY RECOVERY TEST")
print("-" * 80)

print(f"Original Volatility     : {sigma:.6%}")

print(f"Recovered Call IV       : {recovered_call_iv:.6%}")

print(f"Recovered Put IV        : {recovered_put_iv:.6%}")

recovery_check = (

    np.isclose(
        recovered_call_iv,
        sigma,
        atol=1e-8,
        rtol=0
    )

    and

    np.isclose(
        recovered_put_iv,
        sigma,
        atol=1e-8,
        rtol=0
    )

)

print(
    "Recovery Test:",
    "PASSED" if recovery_check else "FAILED"
)

print("=" * 80)


# ------------------------------------------------------------
# 76. CALCULATING GREEKS USING IMPLIED VOLATILITY
# ------------------------------------------------------------

iv_call_greeks = calculate_greeks(

    S, K, T, r,

    call_iv, q,

    option_type="call"

)

iv_put_greeks = calculate_greeks(

    S, K, T, r,

    put_iv, q,

    option_type="put"

)

iv_greeks_df = pd.DataFrame({

    "Call (Assumed Vol)": call_greeks,

    "Call (IV)": iv_call_greeks,

    "Put (Assumed Vol)": put_greeks,

    "Put (IV)": iv_put_greeks

})

iv_greeks_df.index.name = "Greeks"

print("\nGREEKS COMPARISON USING IMPLIED VOLATILITY")
print("-" * 90)

print(iv_greeks_df.round(6).to_string())

print("=" * 90)


# ------------------------------------------------------------
# 77. VOLATILITY SENSITIVITY ANALYSIS
# ------------------------------------------------------------

iv_range = np.linspace(

    0.01,

    max(0.60, call_iv * 1.2, put_iv * 1.2),

    200

)

iv_call_prices = []

iv_put_prices = []

for vol in iv_range:

    iv_call_prices.append(

        black_scholes(
            S, K, T, r,
            vol, q,
            "call"
        )

    )

    iv_put_prices.append(

        black_scholes(
            S, K, T, r,
            vol, q,
            "put"
        )

    )


# ------------------------------------------------------------
# 78. INTERACTIVE IMPLIED VOLATILITY VISUALISATION
# ------------------------------------------------------------

iv_fig = make_subplots(

    rows=1,

    cols=2,

    subplot_titles=(

        "Call Option Implied Volatility",

        "Put Option Implied Volatility"

    ),

    horizontal_spacing=0.12

)


for option, prices, iv, premium, color, col in [

    (
        "Call",
        iv_call_prices,
        call_iv,
        market_call_price,
        "#00CC96",
        1
    ),

    (
        "Put",
        iv_put_prices,
        put_iv,
        market_put_price,
        "#EF553B",
        2
    )

]:

    # Option premium curve

    iv_fig.add_trace(

        go.Scatter(

            x=iv_range * 100,

            y=prices,

            mode="lines",

            name=f"{option} Premium",

            line=dict(
                color=color,
                width=3
            ),

            hovertemplate=(

                "Volatility: %{x:.2f}%<br>"

                "Premium: ₹%{y:,.2f}"

                "<extra></extra>"

            )

        ),

        row=1,

        col=col

    )

    # Market premium reference

    iv_fig.add_hline(

        y=premium,

        line_dash="dash",

        line_color="gold",

        annotation_text="Market Premium",

        row=1,

        col=col

    )

    # Implied volatility reference

    iv_fig.add_vline(

        x=iv * 100,

        line_dash="dash",

        line_color="cyan",

        annotation_text=f"IV: {iv:.2%}",

        row=1,

        col=col

    )

    # Implied volatility intersection

    iv_fig.add_trace(

        go.Scatter(

            x=[iv * 100],

            y=[premium],

            mode="markers",

            marker=dict(

                color="white",

                size=13,

                symbol="diamond"

            ),

            name=f"{option} IV",

            hovertemplate=(

                "Implied Volatility: %{x:.2f}%<br>"

                "Market Premium: ₹%{y:,.2f}"

                "<extra></extra>"

            )

        ),

        row=1,

        col=col

    )

    iv_fig.update_xaxes(

        title_text="Annualised Volatility (%)",

        ticksuffix="%",

        row=1,

        col=col

    )

    iv_fig.update_yaxes(

        title_text="Option Premium (₹)",

        row=1,

        col=col

    )


# ------------------------------------------------------------
# 79. CUSTOMISING IMPLIED VOLATILITY DASHBOARD
# ------------------------------------------------------------

iv_fig.update_layout(

    title=dict(

        text=(

            "Implied Volatility - Brent's Root-Finding Method"

            "<br><sup>"

            f"Spot: {S:,.0f} | "

            f"Strike: {K:,.0f} | "

            f"Expiry: {days} Days"

            "</sup>"

        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=650,

    hovermode="x unified",

    margin=dict(

        t=120,

        b=100

    ),

    legend=dict(

        orientation="h",

        y=-0.20,

        x=0.5,

        xanchor="center"

    )

)


# ------------------------------------------------------------
# 80. DISPLAYING AND SAVING IV DASHBOARD
# ------------------------------------------------------------

iv_fig.show()

iv_fig.write_html(
    "implied_volatility_analysis.html"
)

print("\nImplied Volatility Dashboard Generated Successfully.")

print("File saved as implied_volatility_analysis.html")

print("\nPHASE 8 EXECUTION COMPLETED")

# ============================================================
# PHASE 9: REAL MARKET DATA INTEGRATION USING YFINANCE
# ============================================================

import yfinance as yf


# ------------------------------------------------------------
# 81. DEFINING MARKET INDICES
# ------------------------------------------------------------

market_indices = {

    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK"

}

historical_period = "2y"

trading_days = 252

volatility_windows = [10, 20, 30, 60]


# ------------------------------------------------------------
# 82. FETCHING HISTORICAL MARKET DATA
# ------------------------------------------------------------

def fetch_market_data(ticker, period="2y"):

    try:

        stock = yf.Ticker(ticker)

        data = stock.history(

            period=period,
            interval="1d",
            auto_adjust=False,
            actions=False

        )

        if data.empty:

            raise ValueError(
                f"No market data available for {ticker}"
            )

        data = data[
            ["Open", "High", "Low", "Close", "Volume"]
        ].copy()

        # Remove missing closing prices

        data = data.dropna(subset=["Close"])

        # Remove invalid closing prices

        data = data[data["Close"] > 0].copy()

        # Remove duplicate observations

        data = data[
            ~data.index.duplicated(keep="last")
        ]

        # Sort observations chronologically

        data = data.sort_index()

        # Remove timezone while retaining local date

        if data.index.tz is not None:

            data.index = (
                data.index
                .tz_convert("Asia/Kolkata")
                .tz_localize(None)
            )

        # Exclude today's potentially incomplete daily candle

        today = (
            pd.Timestamp.now(tz="Asia/Kolkata")
            .tz_localize(None)
            .normalize()
        )

        data = data[data.index < today].copy()

        if len(data) < 61:

            raise ValueError(
                "Insufficient historical observations."
            )

        return data

    except Exception as error:

        raise RuntimeError(
            f"Error fetching {ticker}: {error}"
        ) from error


# ------------------------------------------------------------
# 83. CALCULATING RETURNS AND HISTORICAL VOLATILITY
# ------------------------------------------------------------

def calculate_historical_volatility(
        data,
        windows=(10, 20, 30, 60),
        annualisation=252):

    data = data.copy()

    # Daily simple returns

    data["Daily Return"] = (
        data["Close"].pct_change(fill_method=None)
    )

    # Daily logarithmic returns

    data["Log Return"] = np.log(
        data["Close"] / data["Close"].shift(1)
    )

    # Daily percentage change

    data["Daily Change (%)"] = (
        data["Daily Return"] * 100
    )

    # Rolling annualised historical volatility

    for window in windows:

        data[f"HV_{window}D"] = (

            data["Log Return"]

            .rolling(window=window)

            .std(ddof=1)

            * np.sqrt(annualisation)

        )

    # Cumulative returns

    data["Cumulative Return"] = (

        data["Close"] / data["Close"].iloc[0]

    ) - 1

    # Running maximum

    data["Running Maximum"] = (
        data["Close"].cummax()
    )

    # Drawdown

    data["Drawdown"] = (

        data["Close"] / data["Running Maximum"]

    ) - 1

    return data


# ------------------------------------------------------------
# 84. FETCHING NIFTY AND BANK NIFTY DATA
# ------------------------------------------------------------

market_data = {}

for index_name, ticker in market_indices.items():

    print(f"\nDownloading {index_name} market data...")

    historical_data = fetch_market_data(

        ticker,

        period=historical_period

    )

    historical_data = calculate_historical_volatility(

        historical_data,

        windows=volatility_windows,

        annualisation=trading_days

    )

    market_data[index_name] = historical_data

    print(f"{index_name} downloaded successfully.")

    print(f"Total Observations: {len(historical_data)}")


# Store individual datasets

nifty_data = market_data["NIFTY 50"]

banknifty_data = market_data["BANK NIFTY"]


# ------------------------------------------------------------
# 85. MARKET DATA SUMMARY FUNCTION
# ------------------------------------------------------------

def market_summary(data):

    latest = data.iloc[-1]

    previous = data.iloc[-2]

    annualised_volatility = (

        data["Log Return"].std(ddof=1)

        * np.sqrt(252)

    )

    summary = {

        "Start Date":
            data.index[0].strftime("%d-%m-%Y"),

        "Latest Close Date":
            data.index[-1].strftime("%d-%m-%Y"),

        "Total Observations":
            len(data),

        "Latest Closing Price":
            round(latest["Close"], 2),

        "Previous Closing Price":
            round(previous["Close"], 2),

        "Daily Change (%)":
            round(latest["Daily Change (%)"], 4),

        "Period High":
            round(data["High"].max(), 2),

        "Period Low":
            round(data["Low"].min(), 2),

        "Cumulative Return (%)":
            round(latest["Cumulative Return"] * 100, 4),

        "Annualised Volatility (%)":
            round(annualised_volatility * 100, 4),

        "10-Day HV (%)":
            round(latest["HV_10D"] * 100, 4),

        "20-Day HV (%)":
            round(latest["HV_20D"] * 100, 4),

        "30-Day HV (%)":
            round(latest["HV_30D"] * 100, 4),

        "60-Day HV (%)":
            round(latest["HV_60D"] * 100, 4),

        "Maximum Drawdown (%)":
            round(data["Drawdown"].min() * 100, 4)

    }

    return summary


# ------------------------------------------------------------
# 86. DISPLAYING MARKET SUMMARY
# ------------------------------------------------------------

market_summary_df = pd.DataFrame({

    "NIFTY 50": market_summary(nifty_data),

    "BANK NIFTY": market_summary(banknifty_data)

})

market_summary_df.index.name = "Market Metrics"

print("\n")
print("=" * 85)
print("                    REAL MARKET DATA SUMMARY")
print("=" * 85)

print(market_summary_df.to_string())

print("=" * 85)


# ------------------------------------------------------------
# 87. DISPLAYING LATEST MARKET OBSERVATIONS
# ------------------------------------------------------------

for index_name, data in market_data.items():

    print(f"\n{index_name} - LAST 10 OBSERVATIONS")

    print("-" * 100)

    latest_data = data[[

        "Close",
        "Daily Change (%)",
        "HV_10D",
        "HV_20D",
        "HV_30D",
        "HV_60D"

    ]].tail(10).copy()

    for window in volatility_windows:

        column = f"HV_{window}D"

        latest_data[column] *= 100

        latest_data.rename(

            columns={
                column: f"HV_{window}D (%)"
            },

            inplace=True

        )

    print(latest_data.round(4).to_string())


# ------------------------------------------------------------
# 88. HISTORICAL MARKET DATA DASHBOARD
# ------------------------------------------------------------

market_fig = make_subplots(

    rows=3,

    cols=2,

    subplot_titles=(

        "NIFTY 50 - Historical Prices",

        "BANK NIFTY - Historical Prices",

        "NIFTY 50 - Daily Log Returns",

        "BANK NIFTY - Daily Log Returns",

        "NIFTY 50 - Rolling Volatility",

        "BANK NIFTY - Rolling Volatility"

    ),

    vertical_spacing=0.10,

    horizontal_spacing=0.10

)


# ------------------------------------------------------------
# 89. DEFINING CHART COLOURS
# ------------------------------------------------------------

index_colors = {

    "NIFTY 50": "#00CC96",

    "BANK NIFTY": "#636EFA"

}

volatility_colors = {

    10: "#00CC96",

    20: "#EF553B",

    30: "#FFA15A",

    60: "#AB63FA"

}


# ------------------------------------------------------------
# 90. PLOTTING HISTORICAL MARKET PRICES
# ------------------------------------------------------------

for col, (index_name, data) in enumerate(
        market_data.items(), start=1):

    market_fig.add_trace(

        go.Scatter(

            x=data.index,

            y=data["Close"],

            mode="lines",

            name=index_name,

            line=dict(

                color=index_colors[index_name],

                width=2

            ),

            hovertemplate=(

                "Date: %{x|%d-%m-%Y}<br>"

                "Close: %{y:,.2f}"

                "<extra></extra>"

            )

        ),

        row=1,

        col=col

    )


# ------------------------------------------------------------
# 91. PLOTTING DAILY LOG RETURNS
# ------------------------------------------------------------

    return_colors = np.where(

        data["Log Return"] >= 0,

        "#00CC96",

        "#EF553B"

    )

    market_fig.add_trace(

        go.Bar(

            x=data.index,

            y=data["Log Return"] * 100,

            marker_color=return_colors,

            name=f"{index_name} Returns",

            showlegend=False,

            hovertemplate=(

                "Date: %{x|%d-%m-%Y}<br>"

                "Log Return: %{y:.3f}%"

                "<extra></extra>"

            )

        ),

        row=2,

        col=col

    )


# ------------------------------------------------------------
# 92. PLOTTING ROLLING HISTORICAL VOLATILITY
# ------------------------------------------------------------

    for window in volatility_windows:

        market_fig.add_trace(

            go.Scatter(

                x=data.index,

                y=data[f"HV_{window}D"] * 100,

                mode="lines",

                name=f"{window}-Day HV",

                legendgroup=f"HV_{window}",

                showlegend=(col == 1),

                line=dict(

                    color=volatility_colors[window],

                    width=1.8

                ),

                hovertemplate=(

                    "Date: %{x|%d-%m-%Y}<br>"

                    "Volatility: %{y:.2f}%"

                    "<extra></extra>"

                )

            ),

            row=3,

            col=col

        )


# ------------------------------------------------------------
# 93. CUSTOMISING MARKET DASHBOARD AXES
# ------------------------------------------------------------

for col in [1, 2]:

    market_fig.update_yaxes(

        title_text="Index Value",

        tickformat=",.0f",

        row=1,

        col=col

    )

    market_fig.update_yaxes(

        title_text="Log Return (%)",

        ticksuffix="%",

        row=2,

        col=col

    )

    market_fig.update_yaxes(

        title_text="Annualised Volatility (%)",

        ticksuffix="%",

        row=3,

        col=col

    )

    for row in [1, 2, 3]:

        market_fig.update_xaxes(

            title_text="Date",

            row=row,

            col=col

        )


# ------------------------------------------------------------
# 94. CUSTOMISING MARKET DASHBOARD LAYOUT
# ------------------------------------------------------------

market_fig.update_layout(

    title=dict(

        text=(

            "Historical Market Data & Volatility Analytics"

            "<br><sup>"

            "NIFTY 50 | BANK NIFTY | "

            "2 Years | Daily Data | Yahoo Finance"

            "</sup>"

        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=1300,

    hovermode="x unified",

    legend=dict(

        orientation="h",

        yanchor="bottom",

        y=1.02,

        xanchor="center",

        x=0.5

    ),

    margin=dict(

        l=80,

        r=60,

        t=160,

        b=80

    ),

    font=dict(

        family="Arial",

        size=13

    )

)


# ------------------------------------------------------------
# 95. DISPLAYING AND SAVING MARKET DASHBOARD
# ------------------------------------------------------------

market_fig.show(

    config={

        "displaylogo": False,

        "scrollZoom": True,

        "responsive": True

    }

)

market_fig.write_html(
    "historical_market_dashboard.html"
)

print("\nHistorical Market Dashboard Generated Successfully.")


# ------------------------------------------------------------
# 96. EXTRACTING OPTION PRICING INPUTS
# ------------------------------------------------------------

selected_index = "NIFTY 50"

selected_data = market_data[selected_index]

market_spot = float(
    selected_data["Close"].iloc[-1]
)

market_hv_10 = float(
    selected_data["HV_10D"].iloc[-1]
)

market_hv_20 = float(
    selected_data["HV_20D"].iloc[-1]
)

market_hv_30 = float(
    selected_data["HV_30D"].iloc[-1]
)

market_hv_60 = float(
    selected_data["HV_60D"].iloc[-1]
)

# Default volatility assumption for future pricing

selected_hv = market_hv_20

print("\n")
print("=" * 75)
print("               MARKET-BASED OPTION PRICING INPUTS")
print("=" * 75)

print(f"Selected Index         : {selected_index}")

print(f"Latest Close Date      : {selected_data.index[-1].date()}")

print(f"Latest Closing Price   : {market_spot:,.2f}")

print(f"10-Day Volatility      : {market_hv_10:.4%}")

print(f"20-Day Volatility      : {market_hv_20:.4%}")

print(f"30-Day Volatility      : {market_hv_30:.4%}")

print(f"60-Day Volatility      : {market_hv_60:.4%}")

print(f"Selected Volatility    : {selected_hv:.4%}")

print("=" * 75)


# ------------------------------------------------------------
# 97. EXPORTING HISTORICAL DATASETS
# ------------------------------------------------------------

nifty_data.to_csv(
    "nifty50_historical_data.csv"
)

banknifty_data.to_csv(
    "banknifty_historical_data.csv"
)

market_summary_df.to_csv(
    "market_data_summary.csv"
)

print("\nHistorical datasets exported successfully.")

print("\nPHASE 9 EXECUTION COMPLETED")

# ============================================================
# PHASE 10: HISTORICAL VS IMPLIED VOLATILITY ANALYSIS
# ============================================================


# ------------------------------------------------------------
# 98. SELECTING HISTORICAL VOLATILITY DATA
# ------------------------------------------------------------

selected_index = "NIFTY 50"

selected_data = market_data[selected_index]

hv_10 = float(selected_data["HV_10D"].iloc[-1])

hv_20 = float(selected_data["HV_20D"].iloc[-1])

hv_30 = float(selected_data["HV_30D"].iloc[-1])

hv_60 = float(selected_data["HV_60D"].iloc[-1])

hv_series = selected_data["HV_20D"].dropna()

current_hv = hv_20


# ------------------------------------------------------------
# 99. CALCULATING HISTORICAL VOLATILITY PERCENTILE
# ------------------------------------------------------------

def calculate_hv_percentile(volatility_series):

    volatility_series = volatility_series.dropna()

    if volatility_series.empty:
        raise ValueError("Empty volatility series.")

    latest_volatility = volatility_series.iloc[-1]

    percentile = (
        (volatility_series <= latest_volatility).mean()
        * 100
    )

    return percentile


hv_percentile = calculate_hv_percentile(
    hv_series
)


# ------------------------------------------------------------
# 100. CALCULATING HISTORICAL VOLATILITY RANK
# ------------------------------------------------------------

def calculate_hv_rank(volatility_series):

    volatility_series = volatility_series.dropna()

    if volatility_series.empty:
        raise ValueError("Empty volatility series.")

    current = volatility_series.iloc[-1]

    minimum = volatility_series.min()

    maximum = volatility_series.max()

    if maximum == minimum:
        return np.nan

    rank = (
        (current - minimum)
        / (maximum - minimum)
    ) * 100

    return rank


hv_rank = calculate_hv_rank(
    hv_series
)


# ------------------------------------------------------------
# 101. HISTORICAL VOLATILITY STATISTICS
# ------------------------------------------------------------

hv_statistics = {

    "Current 20-Day HV (%)": current_hv * 100,

    "Mean HV (%)": hv_series.mean() * 100,

    "Median HV (%)": hv_series.median() * 100,

    "Minimum HV (%)": hv_series.min() * 100,

    "Maximum HV (%)": hv_series.max() * 100,

    "Standard Deviation (pp)": hv_series.std() * 100,

    "25th Percentile (%)": hv_series.quantile(0.25) * 100,

    "75th Percentile (%)": hv_series.quantile(0.75) * 100,

    "HV Percentile (%)": hv_percentile,

    "HV Rank (%)": hv_rank

}

hv_statistics_df = pd.DataFrame.from_dict(

    hv_statistics,

    orient="index",

    columns=["Value"]

)

print("\n")
print("=" * 75)
print("              HISTORICAL VOLATILITY STATISTICS")
print("=" * 75)

print(f"Selected Index: {selected_index}")

print(
    f"Observation Date: {selected_data.index[-1].date()}"
)

print("-" * 75)

print(hv_statistics_df.round(4).to_string())

print("=" * 75)


# ------------------------------------------------------------
# 102. OPTION CONTRACT INPUTS
# ------------------------------------------------------------

# Latest completed daily closing price

analysis_spot = float(
    selected_data["Close"].iloc[-1]
)

# Illustrative near-ATM strike

analysis_strike = round(analysis_spot / 50) * 50

analysis_days = 30

analysis_T = analysis_days / 365

analysis_r = 0.065

analysis_q = 0.012

# Set to True when using actual observed option premiums

use_market_premiums = True


# ------------------------------------------------------------
# 103. DEFINING OPTION PREMIUMS
# ------------------------------------------------------------

if use_market_premiums:

    # Enter actual TradingView contract details here.
    # Match the premium and spot observation timestamps.

    analysis_spot = float(
        input("Enter underlying spot price: ")
    )

    analysis_strike = float(
        input("Enter strike price: ")
    )

    analysis_days = float(
        input("Enter remaining calendar days to expiry: ")
    )

    analysis_T = analysis_days / 365

    observed_call = float(
        input("Enter observed call premium: ")
    )

    observed_put = float(
        input("Enter observed put premium: ")
    )

    data_label = "Manually Entered Market Premiums"

else:

    # Demonstration using synthetic option premiums
    # with an assumed volatility of 20%

    demo_volatility = 0.20

    observed_call = black_scholes(

        analysis_spot,
        analysis_strike,
        analysis_T,
        analysis_r,
        demo_volatility,
        analysis_q,
        "call"

    )

    observed_put = black_scholes(

        analysis_spot,
        analysis_strike,
        analysis_T,
        analysis_r,
        demo_volatility,
        analysis_q,
        "put"

    )

    data_label = "Synthetic Premiums - Demonstration"


# ------------------------------------------------------------
# 104. CALCULATING IMPLIED VOLATILITY
# ------------------------------------------------------------

analysis_call_iv = implied_volatility(

    observed_call,
    analysis_spot,
    analysis_strike,
    analysis_T,
    analysis_r,
    analysis_q,
    "call"

)

analysis_put_iv = implied_volatility(

    observed_put,
    analysis_spot,
    analysis_strike,
    analysis_T,
    analysis_r,
    analysis_q,
    "put"

)

average_iv = (
    analysis_call_iv + analysis_put_iv
) / 2


# ------------------------------------------------------------
# 105. CALCULATING IV-HV SPREAD
# ------------------------------------------------------------

call_iv_hv_spread = (
    analysis_call_iv - current_hv
) * 100

put_iv_hv_spread = (
    analysis_put_iv - current_hv
) * 100

average_iv_hv_spread = (
    average_iv - current_hv
) * 100


# ------------------------------------------------------------
# 106. CALCULATING IV/HV RATIO
# ------------------------------------------------------------

iv_hv_ratio = (

    average_iv / current_hv

    if current_hv > 0

    else np.nan

)


# ------------------------------------------------------------
# 107. VOLATILITY COMPARISON TABLE
# ------------------------------------------------------------

volatility_comparison = pd.DataFrame({

    "Metric": [

        "10-Day Historical Volatility (%)",
        "20-Day Historical Volatility (%)",
        "30-Day Historical Volatility (%)",
        "60-Day Historical Volatility (%)",
        "Call Implied Volatility (%)",
        "Put Implied Volatility (%)",
        "Average Implied Volatility (%)",
        "Call IV-HV Spread (pp)",
        "Put IV-HV Spread (pp)",
        "Average IV-HV Spread (pp)",
        "IV/HV Ratio",
        "Historical Volatility Percentile (%)",
        "Historical Volatility Rank (%)"

    ],

    "Value": [

        hv_10 * 100,
        hv_20 * 100,
        hv_30 * 100,
        hv_60 * 100,
        analysis_call_iv * 100,
        analysis_put_iv * 100,
        average_iv * 100,
        call_iv_hv_spread,
        put_iv_hv_spread,
        average_iv_hv_spread,
        iv_hv_ratio,
        hv_percentile,
        hv_rank

    ]

})

volatility_comparison.set_index(
    "Metric",
    inplace=True
)

print("\n")
print("=" * 80)
print("           HISTORICAL VS IMPLIED VOLATILITY ANALYSIS")
print("=" * 80)

print(f"Index                 : {selected_index}")

print(f"Data Source           : {data_label}")

print(f"Spot Price            : {analysis_spot:,.2f}")

print(f"Strike Price          : {analysis_strike:,.2f}")

print(f"Days to Expiry        : {analysis_days}")

print(f"Call Premium          : {observed_call:,.2f}")

print(f"Put Premium           : {observed_put:,.2f}")

print("-" * 80)

print(volatility_comparison.round(4).to_string())

print("=" * 80)


# ------------------------------------------------------------
# 108. VOLATILITY RELATIONSHIP ANALYSIS
# ------------------------------------------------------------

print("\nVOLATILITY RELATIONSHIP")
print("-" * 80)

if average_iv_hv_spread > 0:

    print("Implied volatility is above historical volatility.")

elif average_iv_hv_spread < 0:

    print("Implied volatility is below historical volatility.")

else:

    print("Implied and historical volatility are equal.")

print(
    f"IV-HV Spread: {average_iv_hv_spread:.4f} percentage points"
)

print(f"IV/HV Ratio: {iv_hv_ratio:.4f}")

print("-" * 80)


# ------------------------------------------------------------
# 109. CREATING VOLATILITY ANALYTICS DASHBOARD
# ------------------------------------------------------------

vol_fig = make_subplots(

    rows=2,
    cols=2,

    subplot_titles=(

        "Historical vs Implied Volatility",

        "20-Day Historical Volatility Distribution",

        "Rolling Historical Volatility",

        "IV-HV Spread Across Different Windows"

    ),

    horizontal_spacing=0.12,

    vertical_spacing=0.18

)


# ------------------------------------------------------------
# 110. VOLATILITY COMPARISON BAR CHART
# ------------------------------------------------------------

vol_labels = [

    "10D HV",
    "20D HV",
    "30D HV",
    "60D HV",
    "Call IV",
    "Put IV"

]

vol_values = [

    hv_10 * 100,
    hv_20 * 100,
    hv_30 * 100,
    hv_60 * 100,
    analysis_call_iv * 100,
    analysis_put_iv * 100

]

vol_fig.add_trace(

    go.Bar(

        x=vol_labels,

        y=vol_values,

        marker_color=[

            "#636EFA",
            "#636EFA",
            "#636EFA",
            "#636EFA",
            "#00CC96",
            "#EF553B"

        ],

        text=[f"{v:.2f}%" for v in vol_values],

        textposition="outside",

        showlegend=False

    ),

    row=1,
    col=1

)


# ------------------------------------------------------------
# 111. HISTORICAL VOLATILITY DISTRIBUTION
# ------------------------------------------------------------

vol_fig.add_trace(

    go.Histogram(

        x=hv_series * 100,

        nbinsx=50,

        marker_color="#636EFA",

        opacity=0.80,

        showlegend=False

    ),

    row=1,
    col=2

)

vol_fig.add_vline(

    x=current_hv * 100,

    line_color="cyan",

    line_dash="dash",

    annotation_text="Current HV",

    row=1,
    col=2

)

vol_fig.add_vline(

    x=average_iv * 100,

    line_color="gold",

    line_dash="dash",

    annotation_text="Average IV",

    annotation_position="bottom right",

    row=1,
    col=2

)


# ------------------------------------------------------------
# 112. ROLLING VOLATILITY CHART
# ------------------------------------------------------------

for window in [10, 20, 30, 60]:

    vol_fig.add_trace(

        go.Scatter(

            x=selected_data.index,

            y=selected_data[f"HV_{window}D"] * 100,

            mode="lines",

            name=f"{window}-Day HV",

            line=dict(

                color=volatility_colors[window],

                width=1.5

            )

        ),

        row=2,
        col=1

    )


# ------------------------------------------------------------
# 113. IV-HV SPREAD ACROSS DIFFERENT WINDOWS
# ------------------------------------------------------------

spread_labels = [

    "10-Day",
    "20-Day",
    "30-Day",
    "60-Day"

]

spread_values = [

    (average_iv - hv_10) * 100,

    (average_iv - hv_20) * 100,

    (average_iv - hv_30) * 100,

    (average_iv - hv_60) * 100

]

spread_colors = [

    "#00CC96" if value >= 0 else "#EF553B"

    for value in spread_values

]

vol_fig.add_trace(

    go.Bar(

        x=spread_labels,

        y=spread_values,

        marker_color=spread_colors,

        text=[

            f"{value:.2f} pp"

            for value in spread_values

        ],

        textposition="outside",

        showlegend=False

    ),

    row=2,
    col=2

)

vol_fig.add_hline(

    y=0,

    line_color="white",

    line_dash="dash",

    row=2,
    col=2

)


# ------------------------------------------------------------
# 114. CUSTOMISING DASHBOARD AXES
# ------------------------------------------------------------

vol_fig.update_yaxes(

    title_text="Volatility (%)",

    row=1,
    col=1

)

vol_fig.update_xaxes(

    title_text="Annualised Volatility (%)",

    row=1,
    col=2

)

vol_fig.update_yaxes(

    title_text="Frequency",

    row=1,
    col=2

)

vol_fig.update_yaxes(

    title_text="Annualised Volatility (%)",

    row=2,
    col=1

)

vol_fig.update_yaxes(

    title_text="Spread (Percentage Points)",

    row=2,
    col=2

)


# ------------------------------------------------------------
# 115. CUSTOMISING DASHBOARD LAYOUT
# ------------------------------------------------------------

vol_fig.update_layout(

    title=dict(

        text=(

            "Historical vs Implied Volatility Analytics"

            "<br><sup>"

            f"{selected_index} | "

            f"Spot: {analysis_spot:,.2f} | "

            f"Strike: {analysis_strike:,.0f} | "

            f"{data_label}"

            "</sup>"

        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=950,

    legend=dict(

        orientation="h",

        y=-0.12,

        x=0.5,

        xanchor="center"

    ),

    margin=dict(

        l=80,

        r=60,

        t=130,

        b=120

    )

)


# ------------------------------------------------------------
# 116. DISPLAYING AND SAVING DASHBOARD
# ------------------------------------------------------------

vol_fig.show()

vol_fig.write_html(
    "historical_vs_implied_volatility.html"
)


# ------------------------------------------------------------
# 117. EXPORTING VOLATILITY RESULTS
# ------------------------------------------------------------

volatility_comparison.to_csv(
    "volatility_comparison.csv"
)

hv_statistics_df.to_csv(
    "historical_volatility_statistics.csv"
)

print("\nVolatility Analytics Dashboard Generated Successfully.")

print("Volatility comparison exported successfully.")

print("\nPHASE 10 EXECUTION COMPLETED")

# ============================================================
# PHASE 11: MARKET VS THEORETICAL OPTION PRICING
# ============================================================


# ------------------------------------------------------------
# 118. DEFINING MARKET-BASED PRICING PARAMETERS
# ------------------------------------------------------------

pricing_spot = analysis_spot

pricing_strike = analysis_strike

pricing_T = analysis_T

pricing_r = analysis_r

pricing_q = analysis_q

pricing_sigma = current_hv

pricing_steps = 500

pricing_simulations = 100000


# Validate pricing parameters

validate_inputs(
    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q
)


# ------------------------------------------------------------
# 119. BLACK-SCHOLES-MERTON PRICING
# ------------------------------------------------------------

market_bsm_call = black_scholes(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,
    "call"

)

market_bsm_put = black_scholes(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,
    "put"

)


# ------------------------------------------------------------
# 120. BINOMIAL TREE PRICING
# ------------------------------------------------------------

market_tree_call = binomial_tree(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    N=pricing_steps,

    option_type="call",

    exercise_type="european"

)

market_tree_put = binomial_tree(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    N=pricing_steps,

    option_type="put",

    exercise_type="european"

)


# ------------------------------------------------------------
# 121. MONTE CARLO OPTION PRICING
# ------------------------------------------------------------

market_mc_call = monte_carlo_pricing(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    simulations=pricing_simulations,

    option_type="call",

    seed=42

)

market_mc_put = monte_carlo_pricing(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    simulations=pricing_simulations,

    option_type="put",

    seed=42

)


# ------------------------------------------------------------
# 122. CONSOLIDATING PRICING MODELS
# ------------------------------------------------------------

pricing_models = {

    "Black-Scholes-Merton": {

        "Call": market_bsm_call,
        "Put": market_bsm_put

    },

    "Binomial Tree": {

        "Call": market_tree_call,
        "Put": market_tree_put

    },

    "Monte Carlo": {

        "Call": market_mc_call["Price"],
        "Put": market_mc_put["Price"]

    }

}


# ------------------------------------------------------------
# 123. MARKET VS MODEL COMPARISON FUNCTION
# ------------------------------------------------------------

def compare_market_prices(
        pricing_models,
        observed_call,
        observed_put):

    comparison_data = []

    for model, prices in pricing_models.items():

        call_difference = (
            observed_call - prices["Call"]
        )

        put_difference = (
            observed_put - prices["Put"]
        )

        call_difference_pct = (

            call_difference / prices["Call"] * 100

            if prices["Call"] > 1e-8

            else np.nan

        )

        put_difference_pct = (

            put_difference / prices["Put"] * 100

            if prices["Put"] > 1e-8

            else np.nan

        )

        comparison_data.append({

            "Pricing Model": model,

            "Call Model Price": prices["Call"],

            "Call Observed Price": observed_call,

            "Call Difference": call_difference,

            "Call Difference (%)": call_difference_pct,

            "Put Model Price": prices["Put"],

            "Put Observed Price": observed_put,

            "Put Difference": put_difference,

            "Put Difference (%)": put_difference_pct

        })

    return pd.DataFrame(
        comparison_data
    ).set_index("Pricing Model")


market_comparison_df = compare_market_prices(

    pricing_models,

    observed_call,

    observed_put

)


# ------------------------------------------------------------
# 124. DISPLAYING MARKET PARAMETERS
# ------------------------------------------------------------

print("\n")
print("=" * 90)
print("                MARKET VS THEORETICAL OPTION PRICING")
print("=" * 90)

print(f"Underlying Index       : {selected_index}")

print(f"Premium Source         : {data_label}")

print(f"Underlying Price       : {pricing_spot:,.2f}")

print(f"Strike Price           : {pricing_strike:,.2f}")

print(f"Days to Expiry         : {analysis_days}")

print(f"Risk-Free Rate         : {pricing_r:.2%}")

print(f"Dividend Yield         : {pricing_q:.2%}")

print(f"Historical Volatility  : {pricing_sigma:.4%}")

print(f"Call IV                : {analysis_call_iv:.4%}")

print(f"Put IV                 : {analysis_put_iv:.4%}")

print(f"Binomial Steps         : {pricing_steps}")

print(f"Monte Carlo Simulations: {pricing_simulations:,}")

print("=" * 90)


# ------------------------------------------------------------
# 125. CALL OPTION COMPARISON
# ------------------------------------------------------------

call_comparison_market = market_comparison_df[[

    "Call Model Price",

    "Call Observed Price",

    "Call Difference",

    "Call Difference (%)"

]].copy()

print("\nCALL OPTION PRICING COMPARISON")

print("-" * 100)

print(
    call_comparison_market.round(4).to_string()
)


# ------------------------------------------------------------
# 126. PUT OPTION COMPARISON
# ------------------------------------------------------------

put_comparison_market = market_comparison_df[[

    "Put Model Price",

    "Put Observed Price",

    "Put Difference",

    "Put Difference (%)"

]].copy()

print("\nPUT OPTION PRICING COMPARISON")

print("-" * 100)

print(
    put_comparison_market.round(4).to_string()
)

print("=" * 100)


# ------------------------------------------------------------
# 127. MARKET-BASED MODEL CONVERGENCE
# ------------------------------------------------------------

model_validation_df = pd.DataFrame({

    "Model": [

        "Black-Scholes-Merton",

        "Binomial Tree",

        "Monte Carlo"

    ],

    "Call Price": [

        market_bsm_call,

        market_tree_call,

        market_mc_call["Price"]

    ],

    "Put Price": [

        market_bsm_put,

        market_tree_put,

        market_mc_put["Price"]

    ],

    "Call Absolute Error": [

        0,

        abs(market_tree_call - market_bsm_call),

        abs(market_mc_call["Price"] - market_bsm_call)

    ],

    "Put Absolute Error": [

        0,

        abs(market_tree_put - market_bsm_put),

        abs(market_mc_put["Price"] - market_bsm_put)

    ]

})

model_validation_df.set_index(

    "Model",

    inplace=True

)

print("\nMODEL CONVERGENCE AGAINST BLACK-SCHOLES")

print("-" * 100)

print(
    model_validation_df.round(6).to_string()
)

print("=" * 100)


# ------------------------------------------------------------
# 128. MONTE CARLO CONFIDENCE INTERVAL ANALYSIS
# ------------------------------------------------------------

print("\nMONTE CARLO CONFIDENCE INTERVAL ANALYSIS")

print("-" * 80)

print(

    f"Call 95% CI: "

    f"[{market_mc_call['Lower CI']:.4f}, "

    f"{market_mc_call['Upper CI']:.4f}]"

)

print(

    f"Put 95% CI : "

    f"[{market_mc_put['Lower CI']:.4f}, "

    f"{market_mc_put['Upper CI']:.4f}]"

)

print(

    f"Call Standard Error: "

    f"{market_mc_call['Standard Error']:.6f}"

)

print(

    f"Put Standard Error : "

    f"{market_mc_put['Standard Error']:.6f}"

)

print("=" * 80)


# ------------------------------------------------------------
# 129. CALCULATING MARKET-BASED OPTION GREEKS
# ------------------------------------------------------------

market_call_greeks = calculate_greeks(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    option_type="call"

)

market_put_greeks = calculate_greeks(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    pricing_sigma,
    pricing_q,

    option_type="put"

)


# Greeks using implied volatility

market_iv_call_greeks = calculate_greeks(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    analysis_call_iv,
    pricing_q,

    option_type="call"

)

market_iv_put_greeks = calculate_greeks(

    pricing_spot,
    pricing_strike,
    pricing_T,
    pricing_r,
    analysis_put_iv,
    pricing_q,

    option_type="put"

)


# ------------------------------------------------------------
# 130. COMPARING HISTORICAL AND IMPLIED VOLATILITY GREEKS
# ------------------------------------------------------------

market_greeks_df = pd.DataFrame({

    "Call (HV)": market_call_greeks,

    "Call (IV)": market_iv_call_greeks,

    "Put (HV)": market_put_greeks,

    "Put (IV)": market_iv_put_greeks

})

market_greeks_df.index.name = "Greeks"

print("\nOPTION GREEKS - HISTORICAL VS IMPLIED VOLATILITY")

print("-" * 90)

print(
    market_greeks_df.round(6).to_string()
)

print("=" * 90)


# ------------------------------------------------------------
# 131. PUT-CALL PARITY CHECK FOR OBSERVED PREMIUMS
# ------------------------------------------------------------

observed_parity_lhs = (

    observed_call - observed_put

)

observed_parity_rhs = (

    pricing_spot * np.exp(-pricing_q * pricing_T)

    - pricing_strike * np.exp(-pricing_r * pricing_T)

)

parity_deviation = (

    observed_parity_lhs - observed_parity_rhs

)

print("\nOBSERVED PUT-CALL PARITY ANALYSIS")

print("-" * 80)

print(f"Observed Call - Put    : {observed_parity_lhs:.4f}")

print(f"Theoretical Difference : {observed_parity_rhs:.4f}")

print(f"Parity Deviation       : {parity_deviation:.4f}")

print("=" * 80)


# ------------------------------------------------------------
# 132. PRICING COMPARISON DASHBOARD
# ------------------------------------------------------------

comparison_fig = make_subplots(

    rows=2,

    cols=2,

    subplot_titles=(

        "Call Option Pricing Comparison",

        "Put Option Pricing Comparison",

        "Call Premium Difference (%)",

        "Put Premium Difference (%)"

    ),

    horizontal_spacing=0.12,

    vertical_spacing=0.20

)


# ------------------------------------------------------------
# 133. DEFINING MODEL LABELS AND COLOURS
# ------------------------------------------------------------

model_names = [

    "Black-Scholes",

    "Binomial Tree",

    "Monte Carlo",

    "Observed"

]

model_colors = [

    "#636EFA",

    "#00CC96",

    "#AB63FA",

    "#FFA15A"

]

call_model_values = [

    market_bsm_call,

    market_tree_call,

    market_mc_call["Price"],

    observed_call

]

put_model_values = [

    market_bsm_put,

    market_tree_put,

    market_mc_put["Price"],

    observed_put

]


# ------------------------------------------------------------
# 134. CALL AND PUT COMPARISON CHARTS
# ------------------------------------------------------------

for col, values in [

    (1, call_model_values),

    (2, put_model_values)

]:

    comparison_fig.add_trace(

        go.Bar(

            x=model_names,

            y=values,

            marker_color=model_colors,

            text=[

                f"{value:,.2f}"

                for value in values

            ],

            textposition="outside",

            showlegend=False,

            hovertemplate=(

                "Model: %{x}<br>"

                "Premium: %{y:,.2f}"

                "<extra></extra>"

            )

        ),

        row=1,

        col=col

    )

    comparison_fig.update_yaxes(

        title_text="Option Premium",

        range=[0, max(values) * 1.20],

        row=1,

        col=col

    )


# ------------------------------------------------------------
# 135. PERCENTAGE PRICING DIFFERENCE CHARTS
# ------------------------------------------------------------

for col, column in [

    (1, "Call Difference (%)"),

    (2, "Put Difference (%)")

]:

    differences = market_comparison_df[column]

    difference_colors = [

        "#00CC96" if value >= 0 else "#EF553B"

        for value in differences

    ]

    comparison_fig.add_trace(

        go.Bar(

            x=model_names[:3],

            y=differences,

            marker_color=difference_colors,

            text=[

                f"{value:.2f}%"

                if np.isfinite(value)

                else "N/A"

                for value in differences

            ],

            textposition="outside",

            showlegend=False,

            hovertemplate=(

                "Model: %{x}<br>"

                "Difference: %{y:.2f}%"

                "<extra></extra>"

            )

        ),

        row=2,

        col=col

    )

    comparison_fig.add_hline(

        y=0,

        line_color="white",

        line_dash="dash",

        row=2,

        col=col

    )

    comparison_fig.update_yaxes(

        title_text="Pricing Difference (%)",

        row=2,

        col=col

    )


# ------------------------------------------------------------
# 136. CUSTOMISING DASHBOARD LAYOUT
# ------------------------------------------------------------

comparison_fig.update_layout(

    title=dict(

        text=(

            "Multi-Model Option Pricing Comparison"

            "<br><sup>"

            f"{selected_index} | "

            f"Spot: {pricing_spot:,.2f} | "

            f"Strike: {pricing_strike:,.0f} | "

            f"HV: {pricing_sigma:.2%} | "

            f"{data_label}"

            "</sup>"

        ),

        x=0.5,

        xanchor="center"

    ),

    template="plotly_dark",

    height=950,

    margin=dict(

        l=80,

        r=60,

        t=130,

        b=100

    ),

    font=dict(

        family="Arial",

        size=13

    )

)


# ------------------------------------------------------------
# 137. DISPLAYING AND SAVING DASHBOARD
# ------------------------------------------------------------

comparison_fig.show(

    config={

        "displaylogo": False,

        "scrollZoom": True,

        "responsive": True

    }

)

comparison_fig.write_html(

    "market_vs_theoretical_pricing.html"

)


# ------------------------------------------------------------
# 138. EXPORTING PRICING RESULTS
# ------------------------------------------------------------

market_comparison_df.to_csv(

    "market_vs_theoretical_pricing.csv"

)

model_validation_df.to_csv(

    "market_model_validation.csv"

)

market_greeks_df.to_csv(

    "market_greeks_comparison.csv"

)

print("\nPricing Comparison Dashboard Generated Successfully.")

print("Pricing results exported successfully.")

print("\nPHASE 11 EXECUTION COMPLETED")