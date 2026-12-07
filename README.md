# Monte Carlo-Based Portfolio Optimization Using the Ising Model
### A Statistical Mechanics Approach to Financial Asset Allocation (NIFTY 100)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📌 Project Overview

This project presents a rigorous interdisciplinary study applying **Statistical Mechanics** and **Econophysics** to **Financial Portfolio Optimization**. 

Using daily trading data from the **NIFTY 100** universe of the **National Stock Exchange of India (NSE)** over a 6-month historical horizon (27-May-2026 to 26-Nov-2026, 126 trading days), the project maps discrete portfolio selection onto an **Ising Spin Glass Hamiltonian**. The ground state (minimum-energy portfolio configuration) is solved using the **Metropolis-Hastings Monte Carlo algorithm** coupled with **Simulated Annealing**.

---

## 📐 Mathematical Framework

### 1. Mapping Markowitz to the Ising Model
In financial portfolio selection, let $s_i \in \{0, 1\}$ denote whether asset $i$ is selected. The objective is to minimize risk, maximize return, and satisfy a cardinality constraint of exactly $K$ assets:

$$E(\vec{s}) = -\sum_{i=1}^N \mu_i s_i + \frac{\lambda}{2}\sum_{i=1}^N \sum_{j=1}^N \Sigma_{ij} s_i s_j + \gamma \left(\sum_{i=1}^N s_i - K\right)^2$$

By substituting the bijective spin transformation:
$$s_i = \frac{\sigma_i + 1}{2}, \quad \sigma_i \in \{-1, +1\}$$

the objective function maps exactly onto the classical **Ising Hamiltonian**:
$$\mathcal{H}(\vec{\sigma}) = -\sum_{i=1}^N h_i \sigma_i + \sum_{1 \le i < j \le N} J_{ij} \sigma_i \sigma_j + E_0$$

where:
* **Coupling Matrix ($J_{ij}$):** $J_{ij} = \frac{\lambda}{4}\Sigma_{ij} + \frac{\gamma}{2}$ (Antiferromagnetic repulsion drives **diversification**).
* **Local Magnetic Field ($h_i$):** $h_i = \frac{\mu_i}{2} - \frac{\lambda}{4}\sum_{j=1}^N \Sigma_{ij} - \gamma\left(\frac{N}{2} - K\right)$ (Expected return exerts field alignment).
* **Energy Constant ($E_0$):** Energy offset benchmark scalar.

### 2. Metropolis-Hastings Simulation with Simulated Annealing
* **Candidate Flip:** Single spin flip $\sigma_k \to -\sigma_k$ computed in $O(N)$ time:
  $$\Delta E = 2\sigma_k \left( h_k - \sum_{j \ne k} J_{kj}\sigma_j \right)$$
* **Metropolis Criterion:** Acceptance probability $P = \min\left(1, \exp(-\Delta E / T)\right)$.
* **Cooling Schedule:** $T(t) = T_0 \cdot \alpha^t$ with $\alpha = 0.9993$.

---

## 📊 Quantitative Results

| Portfolio Strategy | Selected Assets | Annualized Return | Annualized Volatility | Sharpe Ratio ($R_f=6.5\%$) | 6-Month Cumulative Return | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🌟 **Ising MC Optimized** | **10** | **41.87%** | **13.94%** | **2.538** | **+23.08%** | **-7.66%** |
| 📊 **NIFTY 100 Benchmark** | 100 | 13.54% | 12.75% | 0.552 | +6.95% | -10.10% |
| ⚖️ **Equal-Weight Universe** | 31 | 8.45% | 11.77% | 0.166 | +4.28% | -11.25% |
| 🎲 **Random Portfolio** | 10 | 7.48% | 13.93% | 0.071 | +3.78% | -12.30% |

---

## 📁 Repository Structure

```
Stat project/
│
├── data/
│   ├── nifty_100_index.csv         # Uploaded official NSE NIFTY 100 benchmark (126 trading days)
│   └── nifty_100_constituents.csv  # 31 aligned constituent equities + benchmark
│
├── figures/                        # 8 High-resolution (300 DPI) generated figures
│   ├── 01_stock_price_trends.png
│   ├── 02_daily_returns_distribution.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_energy_convergence.png
│   ├── 05_risk_vs_return.png
│   ├── 06_portfolio_allocation.png
│   ├── 07_portfolio_comparison_bars.png
│   └── 08_cumulative_returns.png
│
├── src/                            # Modular source code
│   ├── __init__.py
│   ├── data_loader.py              # Preprocessing, return computation, moment matrices
│   ├── ising_model.py              # Ising Hamiltonian, J and h formulation, fast delta-E
│   ├── monte_carlo.py              # Metropolis MCMC algorithm & simulated annealing
│   ├── portfolio_analytics.py      # Weights optimization (SLSQP), Sharpe, drawdowns
│   └── visualizations.py           # Matplotlib / Seaborn visualization generator
│
├── app.py                          # Full interactive Streamlit web dashboard
├── run_analysis.py                 # Standalone end-to-end command-line runner
├── REPORT.md                       # Complete 17-section academic project report
└── README.md                       # Documentation & instructions
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Installation
Ensure you have Python 3.10+ installed. Install the required statistical and web libraries:

```bash
pip install pandas numpy scipy matplotlib seaborn streamlit yfinance
```

### 2. Run the Analysis & Generate Figures
To run the full Monte Carlo simulation, output comparison tables, and generate all 8 figures:

```bash
python run_analysis.py
```

### 3. Launch the Interactive Streamlit Dashboard
To launch the interactive dashboard with live parameter sliders:

```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📈 Visualizations Overview

1. **Stock Price Trends:** Normalized price paths ($P_t / P_0 \times 100$) highlighting market leaders vs. laggards.
2. **Returns Distribution:** Empirical daily log return distribution with Gaussian parametric density and KDE overlays.
3. **Correlation Heatmap:** $31 \times 31$ cross-asset correlation matrix detailing intra- and inter-sector relationships.
4. **Energy Convergence:** Hamiltonian energy trajectory and temperature cooling over 12,000 Monte Carlo steps.
5. **Risk vs. Return:** Markowitz risk-return coordinate space with individual equities and portfolio frontiers.
6. **Stock Allocation:** Donut chart of optimal weights ($\sum w_i = 100\%$).
7. **Cross-Portfolio Bars:** Side-by-side grouped bar chart of returns, volatility, and cumulative gains.
8. **Cumulative Wealth:** Historical growth of an initial ₹10,000 capital across all 4 investment strategies.

---

## 🎓 Academic Report
For the complete academic paper with literature review, full mathematical proofs, and discussion, see **[REPORT.md](REPORT.md)**.
