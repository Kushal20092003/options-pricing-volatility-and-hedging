# Technical Documentation

## Options Pricing, Volatility Analytics and Dynamic Hedging

**Author:** Kushal Dutia  
**Programming Language:** Python  
**Application Framework:** Streamlit  
**Financial Instruments:** NIFTY 50 and BANK NIFTY European Index Options

---

## 1. System Architecture

The project consists of two primary Python files.

| File | Functionality |
|---|---|
| `options_pricing_engine.py` | Mathematical pricing models, statistical computations, simulations and quantitative analysis |
| `app.py` | Interactive dashboard, user inputs, visualisations and research experiments |

The application integrates the following components.

- Historical market data acquisition
- Option contract specification
- Volatility estimation
- Theoretical option valuation
- Risk sensitivity analysis
- Market premium comparison
- Numerical model validation
- Variance reduction experiments
- Dynamic delta hedging simulations

---

## 2. Input Parameters

The application allows users to modify financial parameters and numerical model settings through an interactive sidebar.

### 2.1 Market and Contract Parameters

| Parameter | Example Input | Description |
|---|---:|---|
| Underlying | NIFTY 50 | Selected market index |
| Spot Price | 25000 | Current or hypothetical underlying price |
| Strike Price | 25500 | Exercise price of the option |
| Days to Expiry | 29 | Remaining calendar days until expiration |
| Risk-Free Rate | 6.50% | Annualised continuously compounded interest rate |
| Dividend Yield | 1.20% | Annualised continuous dividend yield |
| Volatility | 15.00% | Annualised model volatility |

### 2.2 Numerical Parameters

| Parameter | Example Input | Description |
|---|---:|---|
| Historical Volatility Window | 20 | Trading days used to estimate volatility |
| Binomial Tree Steps | 500 | Number of discrete time intervals |
| Monte Carlo Simulations | 100000 | Number of simulated terminal outcomes |
| Visualised Price Paths | 100 | Number of simulated paths displayed |
| Independent Trials | 100 | Repetitions used for estimator evaluation |
| Hedging Simulation Paths | 5000 | Simulated paths used for hedging analysis |
| Transaction Cost | 2 bps | Proportional cost of trading |

### 2.3 Input Conventions

- Interest rates and volatility are entered as percentages in the dashboard.
- Percentage inputs are converted into decimal form for mathematical calculations.
- Time to expiration is expressed in years using a 365-day convention.
- Historical volatility is annualised using 252 trading days.
- One basis point represents 0.01%.
- Option premiums and hedging results are expressed per unit before contract lot-size adjustments.

---

## 3. Market Data Processing

Historical market data is obtained using Yahoo Finance through the yfinance library.

| Index | Yahoo Finance Symbol |
|---|---|
| NIFTY 50 | ^NSEI |
| BANK NIFTY | ^NSEBANK |

The historical analysis uses approximately two years of daily market observations.

### Data Processing Workflow

1. Retrieve historical closing prices.
2. Calculate daily logarithmic returns.
3. Estimate rolling standard deviations.
4. Annualise historical volatility.
5. Compare volatility across multiple observation windows.

### Logarithmic Returns

$$
R_t=\ln\left(\frac{S_t}{S_{t-1}}\right)
$$

### Annualised Historical Volatility

$$
\sigma_{annual}=\sigma_{daily}\sqrt{252}
$$

Historical volatility is calculated over 10, 20, 30 and 60 trading days.

Shorter observation windows respond more rapidly to recent market movements, while longer windows provide smoother volatility estimates.

---

## 4. Option Pricing Methodology

### 4.1 Black-Scholes-Merton Model

The Black-Scholes-Merton model provides the analytical benchmark for European option valuation.

The model incorporates continuous dividend yield.

$$
d_1=\frac{\ln(S/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt{T}}
$$

$$
d_2=d_1-\sigma\sqrt{T}
$$

#### European Call

$$
C=Se^{-qT}N(d_1)-Ke^{-rT}N(d_2)
$$

#### European Put

$$
P=Ke^{-rT}N(-d_2)-Se^{-qT}N(-d_1)
$$

The analytical premiums serve as reference values for evaluating numerical pricing methods.

### 4.2 Cox-Ross-Rubinstein Binomial Tree

The Binomial Tree model divides the remaining option maturity into discrete time intervals.

$$
\Delta t=\frac{T}{N}
$$

The upward and downward movement factors are calculated as follows.

$$
u=e^{\sigma\sqrt{\Delta t}}
$$

$$
d=\frac{1}{u}
$$

The risk-neutral probability is given by:

$$
p=\frac{e^{(r-q)\Delta t}-d}{u-d}
$$

Option values are calculated using backward induction.

$$
V=e^{-r\Delta t}[pV_u+(1-p)V_d]
$$

Increasing the number of steps generally improves approximation accuracy, although individual pricing errors can fluctuate due to oscillatory convergence.

### 4.3 Monte Carlo Simulation

Underlying prices are simulated using risk-neutral Geometric Brownian Motion.

$$
dS_t=(r-q)S_tdt+\sigma S_tdW_t
$$

The terminal asset price is generated using:

$$
S_T=S_0e^{(r-q-\frac{1}{2}\sigma^2)T+\sigma\sqrt{T}Z}
$$

Where $Z$ follows a standard normal distribution.

#### Call Payoff

$$
C_T=\max(S_T-K,0)
$$

#### Put Payoff

$$
P_T=\max(K-S_T,0)
$$

The estimated option premium is obtained by discounting the average payoff.

$$
\hat V=e^{-rT}\frac{1}{N}\sum_{i=1}^{N}V_T^{(i)}
$$

The simulation framework also calculates estimation uncertainty and confidence intervals.

---

## 5. Option Greeks

Option Greeks quantify the sensitivity of an option premium to changes in underlying market variables.

| Greek | Mathematical Definition | Interpretation |
|---|---|---|
| Delta | $\frac{\partial V}{\partial S}$ | Sensitivity to underlying price |
| Gamma | $\frac{\partial^2V}{\partial S^2}$ | Sensitivity of Delta to underlying price |
| Theta | $\frac{\partial V}{\partial t}$ | Sensitivity to the passage of time |
| Vega | $\frac{\partial V}{\partial \sigma}$ | Sensitivity to volatility |
| Rho | $\frac{\partial V}{\partial r}$ | Sensitivity to interest rates |

### Example Output

| Greek | Call Option | Put Option |
|---|---:|---:|
| Delta | 0.3637 | -0.6353 |
| Gamma | 0.0004 | 0.0004 |
| Theta | -8.1123 | -4.4157 |
| Vega | 26.4392 | 26.4392 |
| Rho | 7.0204 | -13.1355 |

### Interpretation

- A one-point increase in the underlying price increases the call premium by approximately 0.3637 points.
- The same movement decreases the put premium by approximately 0.6353 points.
- Gamma measures the rate at which Delta changes.
- The call option experiences approximately 8.11 points of daily time decay under the selected assumptions.
- A one-percentage-point increase in volatility increases both option premiums by approximately 26.44 points.

These are local sensitivity estimates, assuming other pricing parameters remain unchanged.

Theta is expressed per calendar day. Vega and Rho are expressed per percentage-point change.

---

## 6. Implied Volatility and Market Comparison

Implied volatility is calculated by identifying the volatility parameter that equates the theoretical option premium with the observed market premium.

$$
f(\sigma)=V_{BSM}(\sigma)-V_{market}
$$

Brent's root-finding method is used to solve:

$$
f(\sigma)=0
$$

### Market Premium Inputs

Users manually enter observed call and put premiums corresponding to the same underlying, strike price and expiration date.

The underlying spot price should correspond to the observation time of the option premiums.

### IV-HV Spread

$$
Spread=IV-HV
$$

| Condition | Interpretation |
|---|---|
| IV > HV | Implied volatility exceeds recent realised volatility |
| IV < HV | Implied volatility is below recent realised volatility |
| IV ≈ HV | Implied and historical volatility estimates are similar |

A positive IV-HV spread alone does not establish that an option is overpriced or that selling volatility will be profitable.

### Historical Volatility Rank

$$
HV_{Rank}=\frac{HV_{current}-HV_{min}}{HV_{max}-HV_{min}}\times100
$$

Historical volatility rank measures the current volatility level relative to its historical range.

### Historical Volatility Percentile

Historical volatility percentile measures the proportion of historical volatility observations below the current volatility level.

### Put-Call Parity

$$
C-P=Se^{-qT}-Ke^{-rT}
$$

The application evaluates deviations between observed premiums and the theoretical parity relationship.

Deviations may arise from asynchronous quotations, bid-ask spreads, transaction costs or differences in pricing assumptions.

---

## 7. Dashboard User Guide

| Dashboard Section | Purpose |
|---|---|
| Pricing Models | Compare theoretical option premiums and numerical pricing errors |
| Option Greeks | Analyse individual risk sensitivities |
| Historical Volatility | Examine historical prices and rolling volatility |
| Market Comparison | Compare manually entered premiums with model valuations |
| Pricing Heatmaps | Evaluate simultaneous changes in spot price and volatility |
| Monte Carlo Simulation | Examine simulated price paths and terminal distributions |
| Model Convergence | Evaluate numerical accuracy and computational efficiency |
| Numerical Validation | Verify Greeks, PDE consistency and put-call parity |
| Quantitative Research | Conduct variance reduction and dynamic hedging experiments |

### Pricing Heatmaps

Heatmaps represent theoretical option premiums across combinations of underlying prices and annualised volatility.

The horizontal axis represents the underlying price, while the vertical axis represents volatility.

The colour intensity represents the estimated option premium.

### Terminal Price Distribution

The terminal price distribution summarises simulated underlying prices at expiration.

The dashboard reports:

- Mean terminal price
- Median terminal price
- Theoretical expected terminal price
- Standard deviation
- Distribution percentiles
- Risk-neutral expiry probabilities

The theoretical expected terminal price is calculated as:

$$
E^Q[S_T]=S_0e^{(r-q)T}
$$

Risk-neutral probabilities are used for derivatives valuation and should be distinguished from real-world market forecasts.

---

## 8. Numerical Convergence

### 8.1 Binomial Tree Convergence

Binomial Tree prices are compared against the analytical Black-Scholes-Merton benchmark across increasing numbers of time steps.

#### Absolute Error

$$
AE=|V_{numerical}-V_{BSM}|
$$

#### Relative Error

$$
RE=\frac{|V_{numerical}-V_{BSM}|}{|V_{BSM}|}\times100
$$

### 8.2 Monte Carlo Convergence

For independent Monte Carlo observations, standard error is estimated using:

$$
SE=\frac{s}{\sqrt{N}}
$$

When antithetic variates are employed, standard error is calculated using the independent paired payoff averages.

### 95% Confidence Interval

$$
CI=\hat V\pm1.96SE
$$

The confidence interval measures statistical uncertainty in the estimated option premium.

### Empirical Convergence Rate

The theoretical convergence rate of Monte Carlo standard error is:

$$
SE\propto N^{-1/2}
$$

A log-log regression is fitted using:

$$
\log(SE)=\alpha+\beta\log(N)
$$

The theoretical value of $\beta$ is -0.5.

| Metric | Experimental Result |
|---|---:|
| Theoretical Slope | -0.5000 |
| Estimated Slope | -0.4708 |
| Absolute Deviation | 0.0292 |

The results support the expected inverse square root relationship between simulation count and standard error.

### Computational Complexity

| Pricing Method | Time Complexity |
|---|---|
| Black-Scholes-Merton | O(1) |
| Standard Binomial Tree | O(N²) |
| Terminal Monte Carlo Simulation | O(N) |

Runtime measurements depend on hardware, implementation and system workload.

---

## 9. Numerical Model Validation

### 9.1 Central Finite Differences

Analytical Greeks are compared with numerical approximations obtained by perturbing individual model parameters.

#### Numerical Delta

$$
\Delta\approx\frac{V(S+h)-V(S-h)}{2h}
$$

#### Numerical Gamma

$$
\Gamma\approx\frac{V(S+h)-2V(S)+V(S-h)}{h^2}
$$

Similar finite difference approximations are applied to Theta, Vega and Rho with appropriate sign and unit adjustments.

### 9.2 Black-Scholes PDE Verification

The pricing engine evaluates the Black-Scholes partial differential equation.

$$
\Theta+(r-q)S\Delta+\frac{1}{2}\sigma^2S^2\Gamma-rV=0
$$

Theta is converted to annual units before evaluating the equation.

A residual close to zero indicates numerical consistency with the governing pricing equation.

### 9.3 Validation Results

| Validation Metric | Result |
|---|---:|
| Total Greek Tests | 10 |
| Tests Passed | 10 |
| Success Rate | 100% |
| Call PDE Residual | -0.00117298 |
| Put PDE Residual | -0.00117296 |
| Theoretical Put-Call Parity Error | 0.0000 |

These results correspond to the selected experimental parameters.

---

## 10. Monte Carlo Variance Reduction

### Research Objective

Evaluate whether variance reduction techniques improve estimation precision under equal payoff evaluation budgets.

### 10.1 Standard Monte Carlo

Independent random samples are generated to estimate the discounted expected option payoff.

This method serves as the baseline estimator.

### 10.2 Antithetic Variates

Each standard normal random variable is paired with its opposite.

$$
\hat V_{AV}=\frac{V(Z)+V(-Z)}{2}
$$

Averaging negatively correlated payoff observations can reduce estimator variance.

### 10.3 Control Variates

A correlated variable with a known expected value is used to adjust the Monte Carlo estimator.

$$
\hat V_{CV}=\bar X-\beta(\bar Y-E[Y])
$$

The theoretical optimal adjustment coefficient is:

$$
\beta^*=\frac{Cov(X,Y)}{Var(Y)}
$$

The control variable uses the relationship between the simulated underlying price and its known risk-neutral expectation.

### 10.4 Evaluation Metrics

#### Estimated Bias

$$
Bias=\frac{1}{M}\sum_{i=1}^{M}\hat V_i-V_{BSM}
$$

#### Root Mean Squared Error

$$
RMSE=\sqrt{\frac{1}{M}\sum_{i=1}^{M}(\hat V_i-V_{BSM})^2}
$$

#### Variance Reduction

$$
VR=\left(1-\frac{Var(\hat V_{reduced})}{Var(\hat V_{standard})}\right)\times100
$$

### 10.5 Experimental Results

The experiment uses 100 independent trials with 10,000 payoff evaluations per trial.

| Method | Estimated Bias | Variance | RMSE | Variance Reduction |
|---|---:|---:|---:|---:|
| Standard Monte Carlo | 0.1543 | 22.6717 | 4.7401 | 0% |
| Antithetic Variates | -0.2357 | 16.7248 | 4.0759 | 26.23% |
| Control Variates | 0.1743 | 7.6817 | 2.7632 | 66.12% |

Control Variates achieved the lowest estimator variance and RMSE among the methods evaluated.

---

## 11. Dynamic Delta Hedging

### Research Objective

Investigate how hedging frequency and transaction costs influence the replication accuracy of a short European option position.

### 11.1 Portfolio Construction

The hedged portfolio consists of:

- A short European option.
- A dynamically adjusted underlying position.
- A cash or borrowing account.

The portfolio value is represented by:

$$
\Pi_t=-V_t+\Delta_tS_t+B_t
$$

The underlying position is periodically adjusted to offset the option's Delta exposure.

### 11.2 Simulation Procedure

1. Calculate the initial option premium and Delta.
2. Simulate underlying asset price paths.
3. Establish the initial hedge.
4. Recalculate Delta at scheduled intervals.
5. Adjust the underlying position.
6. Account for financing, dividends and transaction costs.
7. Liquidate the hedge at expiration.
8. Calculate terminal portfolio profit and loss.

### 11.3 Transaction Costs

Proportional transaction costs are applied to the traded underlying value.

$$
TC_t=cS_t|\Delta_t-\Delta_{t-1}|
$$

Where $c$ represents the transaction cost rate.

The simulation includes initial hedge construction and final liquidation costs.

### 11.4 Hedging Performance Metrics

| Metric | Interpretation |
|---|---|
| Mean Gross P&L | Average terminal outcome before transaction costs |
| Mean Net P&L | Average terminal outcome after transaction costs |
| P&L Volatility | Standard deviation of terminal P&L |
| Gross RMSE | Replication error before transaction costs |
| Net RMSE | Replication error after transaction costs |
| Average Transaction Cost | Average cost of hedge execution |
| 5th Percentile P&L | Lower-tail portfolio outcome |
| 95th Percentile P&L | Upper-tail portfolio outcome |

### 11.5 Experimental Results

| Parameter | Value |
|---|---:|
| Simulation Paths | 5,000 |
| Model Volatility | 15% |
| Simulated Volatility | 15% |
| Transaction Cost | 2 basis points |
| Hedge Frequencies Tested | 9 |
| Unhedged Net RMSE | 510.5975 |
| Minimum Net RMSE | 49.3473 |
| Best Tested Hedge Intervals | 60 |
| Net RMSE Reduction | 90.34% |
| P&L Volatility Reduction | 90.80% |

Increasing hedging frequency reduced replication error while generating higher transaction costs.

The lowest observed net RMSE occurred at 60 intervals under the selected simulation assumptions. The optimal frequency may change under different volatility and transaction cost scenarios.

---

## 12. Reproducing the Experiments

Install the required dependencies.

```bash
python3 -m pip install numpy pandas scipy matplotlib plotly streamlit yfinance
```

Run the standalone pricing engine.

```bash
python3 options_pricing_engine.py
```

Launch the interactive dashboard.

```bash
python3 -m streamlit run app.py
```

To reproduce the documented numerical experiments, use the following settings.

| Parameter | Input |
|---|---:|
| Underlying | NIFTY 50 |
| Spot Price | 25000 |
| Strike Price | 25500 |
| Days to Expiry | 29 |
| Volatility Source | Manual |
| Annualised Volatility | 15% |
| Risk-Free Rate | 6.5% |
| Dividend Yield | 1.2% |
| Binomial Steps | 500 |
| Monte Carlo Simulations | 100000 |
| Example Call Premium | 300 |
| Example Put Premium | 690 |

Select an expiration date that produces 29 remaining calendar days.

The example option premiums are illustrative inputs. Historical volatility results may change as new market observations become available.

Simulation results may also vary if random seeds, numerical settings or library versions change.

---

## 13. Limitations

- The pricing framework assumes European-style options.
- Volatility, interest rates and dividend yields are constant within each pricing scenario.
- Geometric Brownian Motion excludes discontinuous price jumps.
- Historical volatility depends on the selected observation period.
- Observed option premiums require manual input.
- The hedging simulation assumes fractional underlying positions.
- Transaction costs are represented through a proportional cost model.
- Bid-ask spreads, liquidity constraints and market impact are not explicitly modelled.
- Risk-neutral simulations do not represent real-world market forecasts.
- The experimental results do not establish live trading profitability.

---
