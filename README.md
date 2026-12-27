
# Options Pricing, Volatility Analytics and Dynamic Hedging

A Python-based derivatives analytics platform for options valuation, volatility analysis, Greeks, Monte Carlo simulation, numerical validation and dynamic delta hedging.


## 1. Project Overview

This project is an interactive derivatives analytics platform developed using Python and Streamlit to explore options valuation, volatility modelling, numerical methods and hedging strategies.

The project focuses on NIFTY 50 and BANK NIFTY options, integrating mathematical pricing models with historical market data, manually entered option premiums and Monte Carlo simulations.

It also investigates the statistical efficiency of variance reduction techniques and the impact of hedging frequency and transaction costs on portfolio risk.

## Technical Documentation

For detailed mathematical derivations, implementation methodology,
input parameters, numerical validation and experimental results,
refer to the [Technical Documentation](DOCUMENTATION.md).

## 2. Project Objectives

- Implement and compare analytical and numerical option pricing models.
- Analyse option price sensitivities using the Greeks.
- Examine historical and implied volatility across different time horizons.
- Evaluate market premiums against theoretical option valuations.
- Investigate numerical convergence and computational efficiency.
- Validate analytical results using finite difference methods.
- Evaluate Monte Carlo variance reduction techniques.
- Examine dynamic delta hedging under transaction costs.

## 3. Dashboard Preview

![Market Overview](Screenshots/market%20overview/1.jpeg)

[View All Dashboard Screenshots](Screenshots/)

## 4. Option Pricing Models

### 4.1 Black-Scholes-Merton Model

Implemented the Black-Scholes-Merton model for European call and put options, incorporating continuous dividend yield.

**Call Option**

$$
C = Se^{-qT}N(d_1)-Ke^{-rT}N(d_2)
$$

**Put Option**

$$
P = Ke^{-rT}N(-d_2)-Se^{-qT}N(-d_1)
$$

Where

$$
d_1=\frac{\ln(S/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}}
$$

$$
d_2=d_1-\sigma\sqrt{T}
$$

| Parameter | Description |
|---|---|
| S | Underlying spot price |
| K | Strike price |
| T | Time to expiration in years |
| r | Risk-free interest rate |
| q | Continuous dividend yield |
| σ | Annualised volatility |
| N(d) | Standard normal cumulative distribution function |

### 4.2 Binomial Tree Model

Implemented the Cox-Ross-Rubinstein binomial tree model using risk-neutral probabilities and backward induction to estimate European option premiums.

The model's convergence is evaluated by increasing the number of time steps and comparing the resulting premiums with the Black-Scholes-Merton benchmark.

### 4.3 Monte Carlo Simulation

Simulated underlying asset prices using risk-neutral Geometric Brownian Motion.

$$
S_T=S_0e^{(r-q-\frac{1}{2}\sigma^2)T+\sigma\sqrt{T}Z}
$$

Where $Z\sim N(0,1)$.

The option premium is estimated by discounting the average simulated payoff.

The simulation framework includes:

- Simulated underlying price paths
- Terminal price distributions
- Standard error estimation
- 95% confidence intervals
- Risk-neutral expiry probabilities
- Statistical convergence analysis

[View Pricing Models](Screenshots/pricing_models/)

[View Monte Carlo Simulations](Screenshots/monte_carlo/)

## 5. Option Greeks and Sensitivity Analysis

Implemented analytical option Greeks to measure exposure to changes in market parameters.

| Greek | Risk Sensitivity |
|---|---|
| Delta | Underlying price movements |
| Gamma | Changes in Delta |
| Theta | Passage of time |
| Vega | Changes in volatility |
| Rho | Changes in interest rates |

Interactive visualisations demonstrate how these sensitivities change across different underlying price levels.

Pricing heatmaps additionally capture the combined impact of changes in spot price and volatility on call and put premiums.

[View Option Greeks](Screenshots/option_greeks/)

[View Pricing Heatmaps](Screenshots/pricing_heatmaps/)

## 6. Volatility Analytics

### Historical Volatility

Historical market data is retrieved through Yahoo Finance using the yfinance library.

Daily logarithmic returns are calculated using:

$$
R_t=\ln\left(\frac{S_t}{S_{t-1}}\right)
$$

Annualised historical volatility is estimated using:

$$
\sigma_{annual}=\sigma_{daily}\sqrt{252}
$$

Rolling historical volatility is analysed across four time horizons.

- 10 trading days
- 20 trading days
- 30 trading days
- 60 trading days

### Implied Volatility

Implied volatility is estimated using Brent's root-finding method by solving:

$$
V_{BSM}(\sigma)-V_{market}=0
$$

Additional analytics include:

- Historical versus implied volatility comparison
- IV-HV spreads
- Historical volatility rank
- Historical volatility percentile
- Call-put implied volatility differences
- Market versus theoretical premium deviations
- Put-call parity diagnostics

[View Volatility Analytics](Screenshots/volatility_analysis/)

## 7. Numerical Convergence and Model Validation

The pricing models are evaluated using numerical accuracy, statistical precision and computational efficiency.

### Experimental Parameters

| Parameter | Value |
|---|---:|
| Underlying | NIFTY 50 |
| Spot Price | 25,000 |
| Strike Price | 25,500 |
| Days to Expiration | 29 |
| Annualised Volatility | 15% |
| Risk-Free Rate | 6.5% |
| Dividend Yield | 1.2% |
| Binomial Tree Steps | 500 |
| Monte Carlo Simulations | 100,000 |

### Model Pricing Comparison

| Pricing Model | Call Premium | Put Premium |
|---|---:|---:|
| Black-Scholes-Merton | 256.8713 | 649.3432 |
| Binomial Tree | 256.9350 | 649.4070 |
| Monte Carlo | 257.6483 | 650.0034 |

### Convergence Analysis

Monte Carlo standard error theoretically decreases at the following rate:

$$
SE(\hat{V})\propto\frac{1}{\sqrt{N}}
$$

A log-log regression was performed to estimate the empirical convergence rate.

| Metric | Result |
|---|---:|
| Theoretical Convergence Slope | -0.5000 |
| Empirical Convergence Slope | -0.4708 |
| Absolute Deviation | 0.0292 |
| Binomial Tree Relative Call Pricing Error | 0.0248% |

The empirical results demonstrate convergence towards the analytical benchmark and support the theoretical relationship between simulation count and estimation precision.

[View Model Convergence](Screenshots/model_convergence/)

### Numerical Validation

Analytical Greeks are independently approximated using central finite difference methods.

The implementation also verifies the Black-Scholes partial differential equation.

$$
\frac{\partial V}{\partial t}
+(r-q)S\frac{\partial V}{\partial S}
+\frac{1}{2}\sigma^2S^2\frac{\partial^2V}{\partial S^2}
-rV=0
$$

Theoretical put-call parity is verified using:

$$
C-P=Se^{-qT}-Ke^{-rT}
$$

| Validation Metric | Result |
|---|---:|
| Greek Validation Tests | 10 |
| Tests Passed | 10 |
| Success Rate | 100% |
| Call PDE Residual | -0.00117298 |
| Put PDE Residual | -0.00117296 |
| Theoretical Put-Call Parity Deviation | 0.0000 |

All ten Greek validation tests passed within the specified numerical tolerance for the selected experimental parameters.

## 8. Quantitative Research Experiments

### 8.1 Monte Carlo Variance Reduction

This experiment investigates whether statistical variance reduction techniques can improve option pricing precision under equal payoff evaluation budgets.

Three estimation techniques were compared:

- Standard Monte Carlo
- Antithetic Variates
- Control Variates

Each method was evaluated using 100 independent trials with 10,000 payoff evaluations per trial.

Variance reduction is calculated as:

$$
VR=\left(1-\frac{Var(\hat{V}_{reduced})}{Var(\hat{V}_{standard})}\right)\times100
$$

#### Experimental Results

| Method | Mean Price | Estimator Variance | RMSE | Variance Reduction |
|---|---:|---:|---:|---:|
| Standard Monte Carlo | 257.0256 | 22.6717 | 4.7401 | 0% |
| Antithetic Variates | 256.6355 | 16.7248 | 4.0759 | 26.23% |
| Control Variates | 257.0455 | 7.6817 | 2.7632 | 66.12% |

#### Key Findings

- Antithetic Variates reduced estimator variance by 26.23%.
- Control Variates reduced estimator variance by 66.12%.
- Control Variates reduced RMSE by approximately 41.71%.
- Control Variates achieved the highest statistical precision among the three methods tested.

[View Variance Reduction Results](Screenshots/variance_reduction/)

### 8.2 Dynamic Delta Hedging

This experiment investigates the relationship between hedging frequency, transaction costs and option replication error.

A short European call position is dynamically hedged by adjusting the underlying asset exposure according to the option's Delta.

The hedged portfolio is represented as:

$$
\Pi_t=-V_t+\Delta_t S_t+B_t
$$

Where $B_t$ represents the associated cash or borrowing account.

#### Experimental Setup

| Parameter | Value |
|---|---:|
| Simulation Paths | 5,000 |
| Model Volatility | 15% |
| Simulated Volatility | 15% |
| Transaction Cost | 2 basis points |
| Hedge Frequencies Tested | 9 |

#### Hedging Performance

| Hedge Intervals | P&L Volatility | Net RMSE | Average Transaction Cost |
|---:|---:|---:|---:|
| 0 | 510.62 | 510.60 | 0.00 |
| 1 | 313.75 | 313.84 | 3.66 |
| 2 | 233.15 | 233.37 | 4.81 |
| 4 | 169.77 | 169.85 | 6.05 |
| 6 | 135.25 | 135.40 | 6.88 |
| 12 | 97.61 | 97.88 | 8.57 |
| 20 | 79.48 | 80.26 | 10.20 |
| 30 | 64.88 | 65.92 | 11.72 |
| 60 | 46.97 | 49.35 | 15.17 |

All monetary results are expressed in premium points per unit.

#### Key Findings

- Dynamic Delta Hedging reduced net replication RMSE by 90.34% compared with the unhedged position.
- P&L standard deviation decreased by approximately 90.80%.
- The magnitude of the fifth-percentile loss decreased by approximately 91.65%.
- Increasing hedging frequency reduced replication error while increasing transaction costs.
- Sixty hedging intervals produced the lowest net RMSE among the tested frequencies.

The experiment demonstrates the practical trade-off between risk reduction and transaction costs in derivatives portfolio management.

[View Dynamic Delta Hedging Results](Screenshots/delta_hedging/)

## 9. Key Quantitative Findings

| Performance Metric | Result |
|---|---:|
| Binomial Tree Relative Call Pricing Error | 0.0248% |
| Empirical Monte Carlo Convergence Slope | -0.4708 |
| Numerical Greek Validation | 10/10 Passed |
| Antithetic Variates Variance Reduction | 26.23% |
| Control Variates Variance Reduction | 66.12% |
| Control Variates RMSE Reduction | 41.71% |
| Dynamic Hedging Net RMSE Reduction | 90.34% |
| Hedging P&L Volatility Reduction | 90.80% |

## 10. Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming |
| NumPy | Numerical computation and simulation |
| Pandas | Financial data processing |
| SciPy | Statistical functions and numerical optimisation |
| Matplotlib | Data visualisation |
| Plotly | Interactive financial charts |
| Streamlit | Interactive web application |
| yfinance | Historical market data |

## 11. Installation and Usage

### Clone the Repository

```bash
git clone https://github.com/Kushal20092003/options-pricing-volatility-and-hedging.git
```

### Navigate to the Project Directory

```bash
cd options-pricing-volatility-and-hedging
```

### Install Dependencies

```bash
python3 -m pip install numpy pandas scipy matplotlib plotly streamlit yfinance
```

### Run the Options Pricing Engine

```bash
python3 options_pricing_engine.py
```

### Launch the Interactive Dashboard

```bash
python3 -m streamlit run app.py
```

The dashboard can be accessed through the local URL displayed in the terminal.

## 12. Model Assumptions and Limitations

- European-style option exercise.
- Constant volatility, risk-free interest rate and dividend yield under the pricing model.
- Lognormally distributed underlying prices under Geometric Brownian Motion.
- Historical volatility estimates depend on the selected observation window.
- Market option premiums are entered manually.
- Transaction costs are modelled using proportional trading costs.
- Market jumps, liquidity constraints and discrete contract sizes are excluded from the hedging simulation.
- Monte Carlo simulations are conducted under risk-neutral dynamics.
- Numerical and experimental findings are specific to the selected parameters and simulation settings.

## 13. Conclusion

The project demonstrates the application of stochastic modelling, numerical methods, statistical estimation and risk management techniques to derivatives valuation and trading analytics.

The experimental findings highlight the effectiveness of variance reduction techniques in improving Monte Carlo pricing precision and the role of dynamic delta hedging in managing options exposure under transaction costs.
