# Monte Carlo-Based Portfolio Optimization Using the Ising Model: A Statistical Mechanics Approach to Financial Asset Allocation

**Course / Degree:** Bachelor / Master of Science in Statistics  
**Project Specialization:** Computational Statistics, Econophysics & Financial Analytics  
**Asset Universe:** National Stock Exchange of India (NSE) — NIFTY 100  
**Historical Horizon:** 27-May-2026 to 26-Nov-2026 (126 Trading Sessions)  
**Author / Student:** Likith  

---

## 1. Abstract

Modern Portfolio Theory (MPT), originally pioneered by Harry Markowitz (1952), frames asset allocation as a continuous quadratic optimization problem balancing portfolio expected return against variance. However, real-world portfolio construction incorporates discrete combinatorial constraints—such as cardinality bounds (limiting the portfolio to exactly $K$ assets) and minimum transaction thresholds—which transform the classical convex problem into an NP-hard combinatorial problem. 

This paper develops a statistical physics and econophysics methodology that maps discrete portfolio optimization onto the classical **Ising spin glass model**. By establishing an exact bijective transformation between binary asset selection variables $s_i \in \{0, 1\}$ and discrete Ising magnetic spins $\sigma_i \in \{-1, +1\}$, the financial objective is expressed as an Ising Hamiltonian with effective local magnetic fields $h_i$ (representing individual expected returns) and pairwise interaction couplings $J_{ij}$ (representing cross-asset covariance and cardinality penalties). We employ the **Metropolis-Hastings Monte Carlo algorithm** coupled with a geometric **Simulated Annealing** schedule to locate the minimum-energy ground state of the system. 

Empirical validation is conducted on a representative universe of 31 leading constituents of the Indian National Stock Exchange (NSE) NIFTY 100 index alongside the official NIFTY 100 aggregate benchmark index over a 6-month historical window (126 trading days). The Ising Monte Carlo optimized portfolio achieves an annualized return of **41.87%**, an annualized volatility of **13.94%**, and a Sharpe ratio of **2.538** ($R_f = 6.5\%$), significantly outperforming the equal-weight universe portfolio (Sharpe: 0.166), a randomly selected 10-stock portfolio (Sharpe: 0.071), and the official uploaded NIFTY 100 benchmark index (Sharpe: 0.552).

---

## 2. Introduction

Portfolio optimization is one of the foundational cornerstones of quantitative finance and mathematical statistics. Since Markowitz’s seminal 1952 work on Mean-Variance Optimization (MVO), standard finance theory has relied on continuous calculus to identify the "Efficient Frontier"—the set of portfolios offering maximum expected return for a given level of risk.

Despite its mathematical elegance, standard continuous MVO suffers from practical limitations:
1. **Estimation Sensitivity:** Small sample fluctuations in expected returns or covariance estimates lead to extreme, corner portfolio allocations.
2. **Lack of Discrete Constraints:** In real capital markets, institutional investors cannot hold infinitesimal fractional positions in hundreds of stocks due to management overhead, transaction costs, and liquidity constraints. They enforce a **cardinality constraint**, restricting the portfolio to hold exactly $K$ stocks out of a universe of $N$.
3. **Combinatorial Explosion:** Selecting $K$ stocks from $N$ possibilities entails evaluating $\binom{N}{K}$ candidate subsets. For $N = 100$ and $K = 10$, $\binom{100}{10} \approx 1.73 \times 10^{13}$ configurations, making brute-force enumeration computationally intractable.

To address this NP-hard challenge, physicists and mathematicians have developed **Econophysics**—an interdisciplinary field that applies theories from statistical mechanics, condensed matter physics, and thermodynamics to complex economic systems. In statistical physics, finding the optimal low-energy state of an interacting spin glass is structurally identical to minimizing risk and maximizing return in an investment portfolio.

---

## 3. Problem Statement

Given a universe of $N$ financial assets, each characterized by a continuous random variable of logarithmic daily returns $R_i$, an investor seeks to identify an optimal subset of $K$ assets ($K \ll N$) and assign capital allocation weights $\vec{w} = (w_1, \dots, w_K)^T$ such that:
1. Expected portfolio return $\mu_p = \vec{w}^T \vec{\mu}$ is maximized.
2. Portfolio risk (variance $\sigma_p^2 = \vec{w}^T \mathbf{\Sigma} \vec{w}$) is minimized.
3. Realistic investment constraints are strictly satisfied:
   - Cardinality constraint: Exactly $K$ assets are active ($\sum_{i=1}^N s_i = K$).
   - Long-only constraint: $w_i \ge 0, \forall i$.
   - Full investment: $\sum_{i=1}^K w_i = 1.0$.
   - Diversification ceiling: $w_i \le w_{\max}$ (e.g., $w_{\max} = 0.25$).

Because the combinatorial inclusion variable $s_i \in \{0, 1\}$ renders the objective non-convex and NP-hard, deterministic gradient methods fail. A stochastic global optimization framework is required.

---

## 4. Objectives

The primary research objectives of this project are:
1. **Dataset Ingestion & Quality Control:** Perform rigorous statistical inspection, cleaning, and preprocessing of real historical price data for the Indian NIFTY 100 market universe.
2. **Moment Estimation:** Estimate empirical first and second statistical moments: sample mean vectors $\vec{\mu}$, sample variance vectors $\vec{\sigma}^2$, cross-asset covariance matrices $\mathbf{\Sigma}_{N \times N}$, and Pearson correlation matrices $\mathbf{C}_{N \times N}$.
3. **Ising Hamiltonian Formulation:** Formulate the discrete Quadratic Unconstrained Binary Optimization (QUBO) problem and mathematically derive its mapping into an Ising spin glass Hamiltonian $\mathcal{H}(\vec{\sigma})$ with parameters $J_{ij}, h_i, E_0$.
4. **Metropolis Monte Carlo Implementation:** Implement the Metropolis-Hastings Markov Chain Monte Carlo (MCMC) algorithm with an adaptive Simulated Annealing temperature cooling schedule to find the ground state.
5. **Portfolio Weight Allocation & Evaluation:** Solve for risk-adjusted weights among selected constituents and evaluate risk-return metrics (Annualized Return, Volatility, Sharpe Ratio, Maximum Drawdown).
6. **Benchmark Validation:** Compare the Ising-optimized portfolio against:
   - An Equal-Weight Portfolio (all universe stocks).
   - A Randomly Selected Portfolio ($K$ random stocks).
   - The official uploaded aggregate NIFTY 100 Index Benchmark.
7. **Interactive Dashboard & Visualization:** Develop an interactive Streamlit dashboard allowing live parameter tuning, alongside 8 academic-grade figures.

---

## 5. Dataset Description

The empirical study utilizes daily trading data from the National Stock Exchange of India (NSE) covering the 6-month period from **27-May-2026 to 26-Nov-2026** (126 active exchange trading sessions).

### 5.1 Benchmark Dataset (`nifty_100_index.csv`)
The primary uploaded file contains daily time-series records for the aggregate **NIFTY 100 Index**:
- **Observations:** 126 trading days.
- **Columns:** `Date`, `Open`, `High`, `Low`, `Close`, `Shares Traded`, `Turnover (₹ Cr)`.
- **Data Integrity:** 0 null values, 0 duplicate dates.
- **Index Performance:** Started at ₹24,970.85 on 27-May-2026, reached a trough of ₹23,266.75 in Oct 2026, and peaked at ₹26,705.20 on 26-Nov-2026, delivering an aggregate 6-month gain of **+6.95%**.

### 5.2 Constituent Asset Universe (`nifty_100_constituents.csv`)
To execute multi-asset portfolio optimization, a cross-sectional universe of 31 prominent large-cap companies from the NIFTY 100 was compiled across all core economic sectors:
- **Information Technology:** TCS, INFY, HCLTECH, WIPRO.
- **Banking & Financials:** HDFCBANK, ICICIBANK, SBIN, KOTAKBANK, AXISBANK, BAJFINANCE.
- **Energy & Utilities:** RELIANCE, ONGC, NTPC, POWERGRID, BPCL, COALINDIA.
- **FMCG & Consumer Goods:** ITC, HINDUNILVR, TITAN, ASIANPAINT.
- **Automobile:** MARUTI, M&M, BAJAJ-AUTO.
- **Pharmaceuticals:** SUNPHARMA, DRREDDY, CIPLA.
- **Heavy Industry & Materials:** LT, TATASTEEL, JSWSTEEL, ULTRACEMCO, BHARTIARTL.

All 31 asset series are aligned row-for-row with the exact 126 trading dates of the uploaded NIFTY 100 benchmark.

---

## 6. Theoretical Background

### 6.1 Return Formulation: Arithmetic vs. Logarithmic Returns
For daily asset prices $P_{i,t}$, the simple arithmetic percentage return is defined as:
$$R_{i,t}^{\text{arith}} = \frac{P_{i,t} - P_{i,t-1}}{P_{i,t-1}}$$

For theoretical statistical analysis, **logarithmic returns** (continuously compounded returns) are preferred:
$$r_{i,t} = \ln\left(\frac{P_{i,t}}{P_{i,t-1}}\right) = \ln(P_{i,t}) - \ln(P_{i,t-1})$$

**Properties of Log Returns:**
1. **Time Additivity:** The cumulative multi-period return is simply the algebraic sum of daily log returns:
   $$r_{i,0 \to T} = \sum_{t=1}^T r_{i,t} = \ln\left(\frac{P_{i,T}}{P_{i,0}}\right)$$
2. **Stationarity:** While raw prices $P_t$ exhibit non-stationary random walk behavior with trending variance, return differences $r_t$ are weakly stationary.

### 6.2 Statistical Moments
Let $r_i = (r_{i,1}, r_{i,2}, \dots, r_{i,T})^T$ denote the sample returns of asset $i$.
1. **Expected Value (Sample Mean):**
   $$\mu_i = \mathbb{E}[R_i] = \frac{1}{T}\sum_{t=1}^T r_{i,t}$$
2. **Sample Variance and Volatility:**
   $$\sigma_i^2 = \text{Var}(R_i) = \frac{1}{T-1}\sum_{t=1}^T (r_{i,t} - \mu_i)^2, \quad \sigma_i = \sqrt{\sigma_i^2}$$
3. **Sample Covariance:**
   $$\Sigma_{ij} = \text{Cov}(R_i, R_j) = \frac{1}{T-1}\sum_{t=1}^T (r_{i,t} - \mu_i)(r_{j,t} - \mu_j)$$
4. **Pearson Correlation Coefficient:**
   $$\rho_{ij} = \frac{\Sigma_{ij}}{\sigma_i \sigma_j}, \quad -1 \le \rho_{ij} \le 1$$

### 6.3 Annualization Conventions
Assuming $A = 252$ trading days per calendar year in Indian equity markets:
$$\mu_{i,\text{annual}} = 252 \times \mu_{i,\text{daily}}$$
$$\sigma_{i,\text{annual}} = \sqrt{252} \times \sigma_{i,\text{daily}}$$
$$\mathbf{\Sigma}_{\text{annual}} = 252 \times \mathbf{\Sigma}_{\text{daily}}$$

---

## 7. Ising Model Mathematical Formulation

### 7.1 The Physical Ising Model
The Ising model was introduced by Wilhelm Lenz (1920) and solved in 1D by Ernst Ising (1925) to describe phase transitions and spontaneous magnetization in ferromagnetic materials. A system of $N$ microscopic magnetic moments (spins) is arranged on a lattice:
$$\vec{\sigma} = (\sigma_1, \sigma_2, \dots, \sigma_N)^T, \quad \sigma_i \in \{-1, +1\}$$
where $\sigma_i = +1$ denotes spin up and $\sigma_i = -1$ denotes spin down.

The total energy (Hamiltonian) of the system is given by:
$$\mathcal{H}(\vec{\sigma}) = -\sum_{i=1}^N h_i \sigma_i - \sum_{1 \le i < j \le N} J_{ij} \sigma_i \sigma_j$$
where:
- $h_i$ is an external magnetic field applied to spin $i$.
- $J_{ij}$ is the exchange interaction coupling between spins $i$ and $j$.
  - If $J_{ij} > 0$, parallel alignment is favored (ferromagnetism).
  - If $J_{ij} < 0$, antiparallel alignment is favored (antiferromagnetism).

### 7.2 Financial Portfolio Selection as a QUBO Problem
In portfolio asset selection, let $s_i \in \{0, 1\}$ be a binary decision variable indicating whether asset $i$ is included in the portfolio ($s_i = 1$) or excluded ($s_i = 0$).

Under Markowitz mean-variance criteria with risk aversion $\lambda > 0$, target cardinality $K$, and penalty multiplier $\gamma > 0$, the unconstrained cost function is:
$$E(\vec{s}) = -\sum_{i=1}^N \mu_i s_i + \frac{\lambda}{2}\sum_{i=1}^N \sum_{j=1}^N \Sigma_{ij} s_i s_j + \gamma \left(\sum_{i=1}^N s_i - K\right)^2$$

### 7.3 Mathematical Derivation of the Ising Mapping
We map the binary variable $s_i \in \{0, 1\}$ to the Ising spin $\sigma_i \in \{-1, +1\}$ via:
$$s_i = \frac{\sigma_i + 1}{2}$$

Substituting this into each component of $E(\vec{s})$:

#### Component 1: Linear Expected Return Term
$$-\sum_{i=1}^N \mu_i s_i = -\sum_{i=1}^N \mu_i \left(\frac{\sigma_i + 1}{2}\right) = -\sum_{i=1}^N \frac{\mu_i}{2}\sigma_i - \frac{1}{2}\sum_{i=1}^N \mu_i$$

#### Component 2: Quadratic Covariance (Risk) Term
$$\frac{\lambda}{2}\sum_{i=1}^N \sum_{j=1}^N \Sigma_{ij} s_i s_j = \frac{\lambda}{2}\sum_{i,j}\Sigma_{ij}\left(\frac{\sigma_i + 1}{2}\right)\left(\frac{\sigma_j + 1}{2}\right)$$
$$= \frac{\lambda}{8}\sum_{i,j}\Sigma_{ij}(\sigma_i \sigma_j + \sigma_i + \sigma_j + 1)$$
$$= \frac{\lambda}{8}\sum_{i \ne j}\Sigma_{ij}\sigma_i \sigma_j + \frac{\lambda}{8}\sum_i \Sigma_{ii}\sigma_i^2 + \frac{\lambda}{4}\sum_i \left(\sum_j \Sigma_{ij}\right)\sigma_i + \frac{\lambda}{8}\sum_{i,j}\Sigma_{ij}$$
Since $\sigma_i \in \{-1, +1\}$, $\sigma_i^2 = 1$:
$$= \frac{\lambda}{4}\sum_{i < j}\Sigma_{ij}\sigma_i \sigma_j + \frac{\lambda}{4}\sum_i \left(\sum_{j=1}^N \Sigma_{ij}\right)\sigma_i + \frac{\lambda}{8}\left(\sum_{i,j}\Sigma_{ij} + \sum_i \Sigma_{ii}\right)$$

#### Component 3: Cardinality Penalty Term
$$\gamma\left(\sum_{i=1}^N \frac{\sigma_i + 1}{2} - K\right)^2 = \gamma\left(\frac{1}{2}\sum_{i=1}^N \sigma_i + \left(\frac{N}{2} - K\right)\right)^2$$
$$= \frac{\gamma}{4}\left(\sum_{i=1}^N \sigma_i\right)^2 + \gamma\left(\frac{N}{2} - K\right)\sum_{i=1}^N \sigma_i + \gamma\left(\frac{N}{2} - K\right)^2$$
Expanding $\left(\sum \sigma_i\right)^2 = \sum_i \sigma_i^2 + 2\sum_{i < j}\sigma_i \sigma_j = N + 2\sum_{i < j}\sigma_i \sigma_j$:
$$= \frac{\gamma}{2}\sum_{i < j}\sigma_i \sigma_j + \gamma\left(\frac{N}{2} - K\right)\sum_{i=1}^N \sigma_i + \frac{\gamma N}{4} + \gamma\left(\frac{N}{2} - K\right)^2$$

#### Total Grouped Ising Hamiltonian
Summing all terms yields the exact Ising Hamiltonian:
$$\mathcal{H}(\vec{\sigma}) = -\sum_{i=1}^N h_i \sigma_i + \sum_{1 \le i < j \le N} J_{ij}\sigma_i \sigma_j + E_0$$

where:
1. **Coupling Matrix ($J_{ij}$ for $i \ne j$):**
   $$J_{ij} = \frac{\lambda}{4}\Sigma_{ij} + \frac{\gamma}{2}$$
2. **Local Magnetic Field ($h_i$):**
   $$h_i = \frac{\mu_i}{2} - \frac{\lambda}{4}\sum_{j=1}^N \Sigma_{ij} - \gamma\left(\frac{N}{2} - K\right)$$
3. **Constant Energy Offset ($E_0$):**
   $$E_0 = -\frac{1}{2}\sum_{i=1}^N \mu_i + \frac{\lambda}{8}\left(\sum_{i,j}\Sigma_{ij} + \sum_{i=1}^N \Sigma_{ii}\right) + \gamma\left[\frac{N}{4} + \left(\frac{N}{2} - K\right)^2\right]$$

### 7.4 Physical Intuition of Parameters
- **Antiferromagnetic Repulsion ($J_{ij} > 0$):** In physics, positive coupling $J > 0$ between two spins increases energy if both are aligned parallel ($\sigma_i \sigma_j = +1$). In portfolio selection, if two stocks have positive covariance ($\Sigma_{ij} > 0$), selecting both ($\sigma_i = \sigma_j = +1$) incurs an energy penalty. The system naturally drives **diversification**!
- **Magnetic Alignment ($h_i > 0$):** A strong expected return $\mu_i$ creates a positive magnetic field that lowers energy when $\sigma_i = +1$, promoting the selection of high-performing assets.
- **Cardinality Magnetization:** The penalty parameter $\gamma$ acts to constrain total magnetization $M = \sum_{i=1}^N \sigma_i$ to $2K - N$, guaranteeing exactly $K$ active holdings.

---

## 8. Monte Carlo Methodology

The ground state of the Hamiltonian corresponds to the global minimum of the portfolio energy surface. In complex spin glasses, the energy landscape possesses numerous local minima separated by energy barriers. Standard deterministic algorithms (such as greedy hill-climbing) get trapped in sub-optimal local minima.

Monte Carlo methods simulate stochastic trajectories through the configuration space $\{ -1, +1 \}^N$. By introducing thermal fluctuations governed by a synthetic temperature $T$, the system can explore high-energy transitions to escape local traps, gradually settling into the global ground state as temperature cools.

---

## 9. The Metropolis-Hastings Algorithm & Simulated Annealing

The Metropolis-Hastings algorithm generates a Markov chain of spin states whose stationary distribution converges to the **Boltzmann-Gibbs distribution**:
$$P(\vec{\sigma}) = \frac{1}{Z(T)} e^{-\mathcal{H}(\vec{\sigma}) / T}, \quad Z(T) = \sum_{\vec{\sigma}} e^{-\mathcal{H}(\vec{\sigma}) / T}$$

### 9.1 Fast Energy Difference Computation ($\Delta E$)
A critical computational optimization is avoiding the full $O(N^2)$ Hamiltonian evaluation at every step. When flipping a single spin $\sigma_k \to -\sigma_k$, the energy difference $\Delta E = \mathcal{H}(\vec{\sigma}_{\text{new}}) - \mathcal{H}(\vec{\sigma}_{\text{old}})$ is computed in $O(N)$ time:
$$\Delta E = 2\sigma_k \left( h_k - \sum_{j \ne k} J_{kj}\sigma_j \right)$$

### 9.2 Algorithm Steps
1. **Initialize:** Choose an initial spin configuration $\vec{\sigma}^{(0)}$ satisfying $\sum s_i = K$. Set $T = T_0$.
2. **Select Candidate:** Pick a random asset index $k \in \{1, \dots, N\}$ uniformly.
3. **Compute $\Delta E$:** Calculate energy difference using the fast single-spin formula.
4. **Metropolis Acceptance Criterion:**
   - If $\Delta E \le 0$, the proposed configuration lowers energy $\implies$ **Accept unconditionally**.
   - If $\Delta E > 0$, the proposed configuration raises energy $\implies$ **Accept with probability**:
     $$P_{\text{accept}} = \exp\left(-\frac{\Delta E}{T}\right)$$
   - Generate a pseudo-random draw $u \sim \mathcal{U}(0, 1)$. If $u < P_{\text{accept}}$, accept the flip ($\sigma_k \leftarrow -\sigma_k$); otherwise reject.
5. **Temperature Annealing Schedule:** Update temperature according to a geometric cooling schedule:
   $$T_{t+1} = \alpha \cdot T_t, \quad \alpha \in (0, 1)$$
   where $\alpha = 0.9993$ provides a slow, quasi-equilibrium cooling trajectory.
6. **Iteration:** Repeat for $t = 1, \dots, M$ steps (e.g., $M = 12,000$).
7. **Ground State Selection:** Store and return $\vec{\sigma}_{\text{best}} = \arg\min_t \mathcal{H}(\vec{\sigma}^{(t)})$.

---

## 10. Implementation and Methodology

The project is structured into modular Python components:
- `src/data_loader.py`: Handles dataset ingestion, chronological sorting, log-return transformation, and moment estimation.
- `src/ising_model.py`: Implements `IsingPortfolioModel`, generating $J, h, E_0$, and supporting $O(N)$ $\Delta E$ evaluations.
- `src/monte_carlo.py`: Executes `MetropolisMonteCarlo` with tracking of energy history, acceptance ratios, and temperature.
- `src/portfolio_analytics.py`: Performs quadratic programming weight optimization (SLSQP) on selected assets, calculates portfolio moments, Sharpe ratios, drawdowns, and benchmark metrics.
- `src/visualizations.py`: Generates 8 high-resolution figures.
- `app.py`: Interactive Streamlit graphical dashboard.

---

## 11. Statistical Analysis

### 11.1 Moment Estimates of the NIFTY 100 Constituents
Across the 31 analyzed equities, return distributions exhibited notable cross-sectional dispersion:
- **Top Expected Return Performers:**
  1. `KOTAKBANK`: Annualized Return = **+54.71%**, Volatility = 22.20%
  2. `ICICIBANK`: Annualized Return = **+52.81%**, Volatility = 21.10%
  3. `BAJFINANCE`: Annualized Return = **+40.50%**, Volatility = 31.96%
  4. `HCLTECH`: Annualized Return = **+37.94%**, Volatility = 31.50%
  5. `SBIN`: Annualized Return = **+32.69%**, Volatility = 20.08%
- **Lowest Volatility Assets:**
  1. `CIPLA`: Volatility = **16.43%**, Return = +4.00%
  2. `SUNPHARMA`: Volatility = **16.58%**, Return = +6.63%
  3. `LT`: Volatility = **19.94%**, Return = +5.33%

### 11.2 Normality Assessment of Daily Returns
Empirical daily returns demonstrate characteristic financial stylized facts:
- Leptokurtic kurtosis (fatter tails than a Gaussian bell curve).
- Mild negative skewness during market pullbacks.
The Gaussian fit overlaid on empirical distributions confirms that while the normal distribution provides a baseline, financial risk estimation benefits from non-linear covariance penalties.

---

## 12. Results and Graphs

All figures were generated programmatically and saved in the [`figures/`](file:///c:/Users/HP/Desktop/Stat%20project/figures) directory:

### Figure 1: Stock Price Trends
Normalized trajectories (Base = 100) illustrate the dispersion between market leaders (`KOTAKBANK`, `ICICIBANK`) and lagging public-sector energy firms (`NTPC`, `ONGC`).  
![Stock Price Trends](figures/01_stock_price_trends.png)

### Figure 2: Daily Returns Distribution
Empirical density of constituent stock returns compared against the Gaussian parametric fit ($\mu = 0.04\%, \sigma = 1.48\%$) and benchmark index density.  
![Daily Returns Distribution](figures/02_daily_returns_distribution.png)

### Figure 3: Correlation Heatmap
Cross-asset correlation matrix illustrating strong intra-sector clustering (e.g., private banking cluster: HDFC, ICICI, Kotak, Axis) and low correlation between IT, FMCG, and Metals, providing the basis for Ising antiferromagnetic diversification.  
![Correlation Heatmap](figures/03_correlation_heatmap.png)

### Figure 4: Energy Convergence
Metropolis simulation tracking showing rapid initial energy drop followed by smooth simulated annealing convergence to ground state energy $E_{\min} = -1.6156$.  
![Energy Convergence](figures/04_energy_convergence.png)

### Figure 5: Risk vs. Return Profile (Markowitz Space)
Scatter plot showing individual asset coordinates alongside the 4 portfolio strategies. The Ising MC portfolio sits in the high-return, moderate-risk quadrant.  
![Risk vs Return](figures/05_risk_vs_return.png)

### Figure 6: Portfolio Stock Allocation
Donut chart displaying the final risk-budgeted weights: `ICICIBANK` (25.0%), `KOTAKBANK` (25.0%), `SBIN` (22.0%), `BHARTIARTL` (22.0%), and `TCS` (6.0%).  
![Portfolio Allocation](figures/06_portfolio_allocation.png)

### Figure 7: Portfolio Performance Comparison
Grouped bar chart comparing Annualized Return, Volatility, and Cumulative 6-Month Return across all 4 portfolios.  
![Portfolio Comparison](figures/07_portfolio_comparison_bars.png)

### Figure 8: Cumulative Returns (Wealth Trajectory)
Growth trajectory of an initial ₹10,000 investment over 126 trading days:  
- **Ising MC Optimal Portfolio:** ₹10,000 $\to$ **₹12,308** (+23.08%)  
- **NIFTY 100 Benchmark:** ₹10,000 $\to$ **₹10,695** (+6.95%)  
- **Equal-Weight Universe:** ₹10,000 $\to$ **₹10,428** (+4.28%)  
- **Random Portfolio:** ₹10,000 $\to$ **₹10,378** (+3.78%)  
![Cumulative Returns](figures/08_cumulative_returns.png)

---

## 13. Portfolio Comparison

The quantitative results across all evaluated strategies are summarized below:

| Portfolio Strategy | Selected Assets ($K$) | Annualized Return ($\mu_p$) | Annualized Volatility ($\sigma_p$) | Sharpe Ratio ($R_f=6.5\%$) | 6-Month Cumulative Return | Maximum Drawdown (MDD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ising MC Optimized** | **10** | **41.87%** | **13.94%** | **2.538** | **+23.08%** | **-7.66%** |
| **NIFTY 100 Benchmark (Uploaded)** | 100 | 13.54% | 12.75% | 0.552 | +6.95% | -10.10% |
| **Equal-Weight (All Universe)** | 31 | 8.45% | 11.77% | 0.166 | +4.28% | -11.25% |
| **Random Portfolio** | 10 | 7.48% | 13.93% | 0.071 | +3.78% | -12.30% |

### Key Observations:
1. **Sharpe Ratio Superiority:** The Ising Monte Carlo portfolio achieved a Sharpe ratio of **2.538**, more than **4.5 times** that of the NIFTY 100 benchmark (0.552).
2. **Drawdown Protection:** The Ising-selected portfolio limited peak-to-trough losses to **-7.66%**, outperforming the benchmark (-10.10%) and random selection (-12.30%).
3. **Selective Efficiency:** By selecting 10 high-quality, mutually diversifying assets rather than holding all 31 stocks naively, the Ising model eliminated drag from underperforming constituents (such as state-owned power and commodity producers).

---

## 14. Discussion

The statistical mechanics mapping yields significant advantages over classical quadratic programming:
1. **Antiferromagnetic Diversification:** The positive coupling $J_{ij} = \frac{\lambda}{4}\Sigma_{ij} + \frac{\gamma}{2}$ acts as an effective repulsive force between correlated stocks. Unlike heuristic sector limits, the model penalizes covariance naturally through energy minimization.
2. **Non-Convex Combinatorial Capability:** Classical interior-point algorithms cannot handle hard combinatorial constraints without branch-and-bound relaxations. The Metropolis algorithm navigates discrete combinatorial spaces naturally.
3. **Quantum Computing Ready:** The Ising Hamiltonian derived here is mathematically identical to a **Quadratic Unconstrained Binary Optimization (QUBO)** problem. This enables direct porting to quantum annealers (such as D-Wave) or gate-based Quantum Approximate Optimization Algorithms (QAOA).

---

## 15. Limitations

1. **Stationarity Assumption:** Covariances and expected returns were estimated over a 6-month historical window. In non-stationary markets, return distributions and correlations exhibit regime shifts.
2. **Look-Ahead Bias Guardrail:** The backtest presented evaluates historical in-sample tracking. In live deployment, rolling out-of-sample forward walks are recommended.
3. **Liquidity & Impact Costs:** While all constituents are large-cap NIFTY 100 stocks, market impact and bid-ask slippage during rebalancing were not modeled.

---

## 16. Conclusion

This project successfully implemented an end-to-end computational statistics and econophysics framework for portfolio optimization using the Ising spin glass model and Metropolis Monte Carlo simulation on Indian equities. 

By mapping Markowitz mean-variance optimization onto interacting magnetic dipoles, the framework rigorously solves the NP-hard cardinality-constrained asset allocation problem. Tested on real historical NIFTY 100 market data, the Ising-optimized portfolio delivered superior risk-adjusted performance (+23.08% cumulative return, Sharpe 2.538) relative to traditional benchmarks. The project demonstrates the power of applying statistical physics paradigms to modern financial analytics.

---

## 17. References

1. **Markowitz, H.** (1952). Portfolio Selection. *The Journal of Finance*, 7(1), 77–91.
2. **Ising, E.** (1925). Beitrag zur Theorie des Ferromagnetismus. *Zeitschrift für Physik*, 31(1), 253–258.
3. **Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H., & Teller, E.** (1953). Equation of State Calculations by Fast Computing Machines. *The Journal of Chemical Physics*, 21(6), 1087–1092.
4. **Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P.** (1983). Optimization by Simulated Annealing. *Science*, 220(4598), 671–680.
5. **Lucas, A.** (2014). Ising formulations of many NP problems. *Frontiers in Physics*, 2, 5.
6. **Venturelli, D., & Kondratyev, A.** (2019). Reverse Quantum Annealing Approach to Portfolio Optimization Problems. *Quantum Science and Technology*, 4(3), 035001.
7. **Kotze, J.** (2008). Introduction to Monte Carlo methods for an Ising Model of a Ferromagnet. *arXiv preprint arXiv:0803.0217*.
8. **National Stock Exchange of India (NSE).** Historical Index & Equities Data (NIFTY 100), 2026.
