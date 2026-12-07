"""
Interactive Streamlit Dashboard: Monte Carlo-Based Portfolio Optimization Using the Ising Model.
A Statistical Mechanics Approach to Financial Asset Allocation (NIFTY 100).
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from src.data_loader import load_stock_data, compute_returns_and_moments
from src.ising_model import IsingPortfolioModel
from src.monte_carlo import MetropolisMonteCarlo
from src.portfolio_analytics import evaluate_comparative_portfolios
from src.visualizations import (
    plot_stock_price_trends, plot_daily_returns_distribution, plot_correlation_heatmap,
    plot_energy_convergence, plot_risk_vs_return, plot_stock_allocation,
    plot_portfolio_comparison_bars, plot_cumulative_returns
)

# Page Configuration
st.set_page_config(
    page_title="Ising Model Portfolio Optimization | NIFTY 100",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.15rem;
        font-weight: 400;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">Monte Carlo Portfolio Optimization Using the Ising Model</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">A Statistical Mechanics & Spin Glass Approach to Asset Allocation on NIFTY 100 Indian Equities</div>', unsafe_allow_html=True)

# Data Loading with Cache
@st.cache_data
def get_data():
    prices, bench, tickers = load_stock_data('data/nifty_100_constituents.csv')
    stats = compute_returns_and_moments(prices, bench)
    return prices, bench, tickers, stats

stock_prices, benchmark_prices, tickers, stats = get_data()

# Sidebar Controls
st.sidebar.header("⚙️ Simulation & Model Parameters")

st.sidebar.subheader("1. Ising Model Settings")
target_k = st.sidebar.slider("Target Cardinality (K stocks)", min_value=5, max_value=20, value=10, step=1)
risk_aversion = st.sidebar.slider(r"Risk Aversion ($\lambda$)", min_value=0.2, max_value=3.0, value=1.2, step=0.1)
penalty_gamma = st.sidebar.slider(r"Cardinality Penalty ($\gamma$)", min_value=0.5, max_value=5.0, value=2.5, step=0.5)

st.sidebar.subheader("2. Metropolis Monte Carlo")
iterations = st.sidebar.slider("MC Iterations", min_value=2000, max_value=25000, value=12000, step=1000)
init_temp = st.sidebar.slider(r"Initial Temperature ($T_0$)", min_value=1.0, max_value=20.0, value=8.0, step=1.0)
cooling_rate = st.sidebar.slider(r"Cooling Rate ($\alpha$)", min_value=0.990, max_value=0.9999, value=0.9993, step=0.0001, format="%.4f")
random_seed = st.sidebar.number_input("Random Seed", value=42, step=1)

st.sidebar.subheader("3. Portfolio Constraints")
rf_rate = st.sidebar.slider(r"Risk-Free Rate ($R_f$ %)", min_value=4.0, max_value=9.0, value=6.5, step=0.25) / 100.0
max_weight = st.sidebar.slider("Max Single Stock Weight (%)", min_value=15, max_value=40, value=25, step=5) / 100.0

run_sim = st.sidebar.button("🚀 Run Monte Carlo Optimization", type="primary", width="stretch")

# Run Simulation Function
@st.cache_data
def execute_optimization(k, lmbda, gamma, iters, t0, alpha, seed, rf, max_w):
    ising = IsingPortfolioModel(
        expected_returns=stats['expected_returns'].values,
        cov_matrix=stats['cov_matrix_annual'].values,
        risk_aversion=lmbda,
        cardinality=k,
        penalty_gamma=gamma
    )
    mc = MetropolisMonteCarlo(
        model=ising, initial_temp=t0, cooling_rate=alpha, min_temp=0.001, seed=seed
    )
    mc_res = mc.run_simulation(iterations=iters)
    
    eval_res = evaluate_comparative_portfolios(
        best_binary=mc_res['best_binary'],
        tickers=tickers,
        expected_returns=stats['expected_returns'],
        cov_matrix=stats['cov_matrix_annual'],
        daily_returns=stats['stock_returns'],
        bench_returns=stats['bench_returns'],
        risk_free_rate=rf,
        max_weight=max_w,
        seed=seed
    )
    live_dir = os.path.join('figures', 'live')
    os.makedirs(live_dir, exist_ok=True)
    chart_paths = {
        'energy': plot_energy_convergence(mc_res, live_dir),
        'risk_return': plot_risk_vs_return(stats['expected_returns'], stats['annual_std'], eval_res, live_dir),
        'allocation': plot_stock_allocation(eval_res['optimized']['weights'], live_dir),
        'bars': plot_portfolio_comparison_bars(eval_res['comparison_table'], live_dir),
        'cumulative': plot_cumulative_returns(eval_res, live_dir),
    }
    return ising, mc_res, eval_res, chart_paths

ising_model, mc_results, eval_results, chart_paths = execute_optimization(
    target_k, risk_aversion, penalty_gamma, iterations, init_temp, cooling_rate, random_seed, rf_rate, max_weight
)

# Navigation Tabs
tabs = st.tabs([
    "📊 Executive Summary",
    "📁 Dataset & EDA",
    "🧮 Ising Model Theory",
    "🎲 Monte Carlo Simulation",
    "💼 Portfolio Allocation",
    "📈 Comparative Performance",
    "📚 Statistical Glossary"
])

# ----------------- TAB 1: EXECUTIVE SUMMARY -----------------
with tabs[0]:
    st.subheader("Key Portfolio Performance Metrics")
    
    p_opt = eval_results['optimized']
    p_bench = eval_results['benchmark']
    p_eq = eval_results['equal_weight']
    p_rand = eval_results['random']
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Annualized Return", f"{p_opt['expected_return']*100:.2f}%", 
                  f"{(p_opt['expected_return'] - p_bench['expected_return'])*100:+.2f}% vs NIFTY 100")
    with c2:
        st.metric("Annualized Volatility", f"{p_opt['volatility']*100:.2f}%", 
                  f"{(p_opt['volatility'] - p_bench['volatility'])*100:+.2f}% vs NIFTY 100", delta_color="inverse")
    with c3:
        st.metric(f"Sharpe Ratio (Rf={rf_rate*100:.2f}%)", f"{p_opt['sharpe_ratio']:.2f}", 
                  f"{p_opt['sharpe_ratio'] - p_bench['sharpe_ratio']:+.2f} vs NIFTY 100")
    with c4:
        st.metric("6-Month Cumulative Return", f"{p_opt['cumulative_total_return']*100:.2f}%", 
                  f"{(p_opt['cumulative_total_return'] - p_bench['cumulative_total_return'])*100:+.2f}% vs NIFTY 100")
        
    st.markdown("---")
    st.subheader("Cross-Portfolio Performance Benchmarking")
    st.dataframe(eval_results['comparison_table'].style.format({
        'Annualized Return (%)': '{:.2f}%',
        'Annualized Volatility (%)': '{:.2f}%',
        'Sharpe Ratio': '{:.3f}',
        '6-Month Cumulative Return (%)': '{:.2f}%',
        'Max Drawdown (%)': '{:.2f}%'
    }), width="stretch")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.image(chart_paths['cumulative'], caption="Figure 8: Wealth Trajectory of ₹10,000 Over 6 Months", width="stretch")
    with col_b:
        st.image(chart_paths['bars'], caption="Figure 7: Bar Chart Comparison Across All Portfolios", width="stretch")

# ----------------- TAB 2: DATASET & EDA -----------------
with tabs[1]:
    st.subheader("Historical Stock Prices & Exploration")
    st.markdown(f"**Universe:** {len(tickers)} Large-Cap NIFTY 100 Companies + Official NIFTY 100 Index Benchmark.")
    st.markdown(f"**Timeline:** `{stock_prices.index[0].strftime('%d-%b-%Y')}` to `{stock_prices.index[-1].strftime('%d-%b-%Y')}` ({len(stock_prices)} trading days).")
    
    with st.expander("🔍 View Raw Price Dataset Table"):
        st.dataframe(stock_prices.head(10), width="stretch")
        
    with st.expander("📊 View Summary Statistics of All Stocks"):
        st.dataframe(stats['summary_df'].style.format('{:.2f}'), width="stretch")
        
    col1, col2 = st.columns(2)
    with col1:
        st.image('figures/01_stock_price_trends.png', caption="Figure 1: Normalized Stock Price Trajectories (Base = 100)", width="stretch")
    with col2:
        st.image('figures/02_daily_returns_distribution.png', caption="Figure 2: Empirical Log Return Distribution vs Gaussian Fit", width="stretch")
        
    st.image('figures/03_correlation_heatmap.png', caption="Figure 3: Cross-Asset Correlation Heatmap (Ising Interaction Couplings)", width="stretch")

# ----------------- TAB 3: ISING MODEL THEORY -----------------
with tabs[2]:
    st.subheader("Mathematical Formulation: Mapping Markowitz to the Ising Model")
    st.markdown(r"""
    ### 1. Modern Portfolio Theory (Markowitz, 1952)
    In continuous portfolio theory, an investor seeks to maximize expected return while minimizing risk:
    $$\min_{w} \quad \frac{\lambda}{2} w^T \mathbf{\Sigma} w - \mu^T w$$
    where $w \in \mathbb{R}^N$ are portfolio weights, $\mu$ is the expected return vector, $\mathbf{\Sigma}$ is the asset covariance matrix, and $\lambda$ is risk aversion.
    
    ### 2. Discrete Asset Selection (QUBO Form)
    When choosing a subset of $K$ assets using binary inclusion variables $s_i \in \{0, 1\}$:
    $$E(s) = -\sum_{i=1}^N \mu_i s_i + \frac{\lambda}{2} \sum_{i=1}^N \sum_{j=1}^N \Sigma_{ij} s_i s_j + \gamma \left( \sum_{i=1}^N s_i - K \right)^2$$
    where $\gamma > 0$ is a quadratic penalty enforcing cardinality $\sum s_i = K$.
    
    ### 3. Mapping to the Classical Ising Spin Glass
    We introduce the bijective spin transformation:
    $$s_i = \frac{\sigma_i + 1}{2} \quad \iff \quad \sigma_i = 2s_i - 1, \quad \sigma_i \in \{-1, +1\}$$
    Substituting into $E(s)$ and expanding yields the Ising Hamiltonian:
    $$\mathcal{H}(\vec{\sigma}) = -\sum_{i=1}^N h_i \sigma_i + \sum_{1 \le i < j \le N} J_{ij} \sigma_i \sigma_j + E_0$$
    
    where:
    * **Pairwise Couplings ($J_{ij}$):**
      $$J_{ij} = \frac{\lambda}{4} \Sigma_{ij} + \frac{\gamma}{2}$$
      *Physical interpretation:* Since $\Sigma_{ij} > 0$ for positively correlated stocks, $J_{ij} > 0$ acts as an **antiferromagnetic repulsion**. If two stocks are correlated, having both spins $+1$ incurs a high energy penalty. The system naturally drives diversification!
    * **Effective Local Magnetic Field ($h_i$):**
      $$h_i = \frac{\mu_i}{2} - \frac{\lambda}{4}\sum_{j=1}^N \Sigma_{ij} - \gamma\left(\frac{N}{2} - K\right)$$
      *Physical interpretation:* High expected return $\mu_i$ exerts a positive magnetic field aligning spin $\sigma_i = +1$ (asset inclusion).
    * **Energy Constant ($E_0$):**
      $$E_0 = -\frac{1}{2}\sum_i \mu_i + \frac{\lambda}{8}\sum_{i,j}\Sigma_{ij} + \frac{\lambda}{8}\sum_i \Sigma_{ii} + \gamma\left[\frac{N}{4} + \left(\frac{N}{2} - K\right)^2\right]$$
    """)

# ----------------- TAB 4: MONTE CARLO SIMULATION -----------------
with tabs[3]:
    st.subheader("Metropolis-Hastings Algorithm with Simulated Annealing")
    st.markdown(r"""
    ### Simulation Protocol:
    1. **Initialize:** Random spin configuration $\vec{\sigma}^{(0)} \in \{-1, +1\}^N$ with $K$ spins set to $+1$.
    2. **Perturbation:** At iteration $t$, select a random asset $k \in \{1, \dots, N\}$ and propose a spin flip $\sigma_k \to -\sigma_k$.
    3. **Fast Energy Difference ($\Delta E$):**
       $$\Delta E = \mathcal{H}(\vec{\sigma}_{\text{new}}) - \mathcal{H}(\vec{\sigma}_{\text{old}}) = 2\sigma_k \left( h_k - \sum_{j \neq k} J_{kj} \sigma_j \right)$$
    4. **Metropolis Acceptance Probability:**
       $$P(\vec{\sigma} \to \vec{\sigma}') = \min\left(1, \exp\left(-\frac{\Delta E}{T(t)}\right)\right)$$
    5. **Simulated Annealing Temperature Decay:**
       $$T(t) = T_0 \cdot \alpha^t$$
    """)
    
    st.image(chart_paths['energy'], caption="Figure 4: Hamiltonian Energy Convergence and Simulated Annealing Temperature Decay", width="stretch")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Initial Energy", f"{mc_results['energy_history'][0]:.4f}")
    m2.metric("Ground State Energy", f"{mc_results['best_energy']:.4f}")
    m3.metric("Selected Stock Count", f"{mc_results['selected_count']} / {target_k}")

# ----------------- TAB 5: PORTFOLIO ALLOCATION -----------------
with tabs[4]:
    st.subheader("Optimized Portfolio Allocation & Selected Assets")
    
    c_left, c_right = st.columns([1, 1])
    with c_left:
        st.image(chart_paths['allocation'], caption="Figure 6: Asset Allocation Weights", width="stretch")
    with c_right:
        st.image(chart_paths['risk_return'], caption="Figure 5: Markowitz Risk-Return Space", width="stretch")
        
    st.subheader("Selected Constituent Allocation Weights")
    opt_w_df = pd.DataFrame(list(eval_results['optimized']['weights'].items()), columns=['Stock Ticker', 'Weight'])
    opt_w_df['Weight (%)'] = (opt_w_df['Weight'] * 100).round(2)
    st.dataframe(opt_w_df.sort_values(by='Weight (%)', ascending=False), width="stretch")

# ----------------- TAB 6: COMPARATIVE PERFORMANCE -----------------
with tabs[5]:
    st.subheader("Backtested Historical Performance & Benchmark Comparison")
    st.markdown("""
    Historical simulation over the 126 trading days from **27-May-2026 to 26-Nov-2026**.
    The **NIFTY 100 Benchmark** reflects the official uploaded NSE index performance.
    """)
    
    st.image(chart_paths['cumulative'], caption="Figure 8: Compounded Portfolio Wealth Trajectories", width="stretch")
    st.image(chart_paths['bars'], caption="Figure 7: Annualized Return, Volatility & 6-Month Cumulative Return", width="stretch")
    
    st.markdown("### Detailed Metrics Table")
    st.dataframe(eval_results['comparison_table'], width="stretch")

# ----------------- TAB 7: STATISTICAL GLOSSARY -----------------
with tabs[6]:
    st.subheader("College-Level Statistics Reference & Concepts")
    st.markdown(r"""
    * **Random Variable ($X$):** A variable whose values depend on outcomes of a random phenomenon. Stock daily return $R_t$ is modeled as a continuous random variable.
    * **Expected Value ($E[X]$ or $\mu$):** The long-run average or probability-weighted central tendency:
      $$\mu = E[X] = \frac{1}{T}\sum_{t=1}^T r_t$$
    * **Variance ($\sigma^2$) and Standard Deviation ($\sigma$):** A measure of dispersion around the mean, representing financial risk / volatility:
      $$\sigma^2 = \text{Var}(X) = \frac{1}{T-1}\sum_{t=1}^T (r_t - \mu)^2, \quad \sigma = \sqrt{\sigma^2}$$
    * **Covariance ($\Sigma_{ij}$):** Measures joint variability between two random variables:
      $$\Sigma_{ij} = \text{Cov}(R_i, R_j) = E[(R_i - \mu_i)(R_j - \mu_j)]$$
    * **Pearson Correlation Coefficient ($\rho_{ij}$):** Standardized covariance ranging between $-1$ and $+1$:
      $$\rho_{ij} = \frac{\Sigma_{ij}}{\sigma_i \sigma_j}$$
    * **Sharpe Ratio ($SR$):** The excess expected return per unit of total risk:
      $$SR = \frac{\mu_p - R_f}{\sigma_p}$$
    * **Monte Carlo Methods:** A class of computational algorithms that rely on repeated random sampling to compute numerical solutions to complex, high-dimensional optimization problems.
    * **Metropolis Algorithm:** A Markov Chain Monte Carlo (MCMC) technique that samples from the Boltzmann probability distribution $P(\vec{\sigma}) \propto e^{-\mathcal{H}(\vec{\sigma})/T}$ to find minimum-energy ground states.
    * **Ising Model:** A mathematical model of ferromagnetism in statistical physics where discrete variables (spins $\sigma_i = \pm 1$) interact via pairwise coupling matrix $J_{ij}$ under external field $h_i$.
    """)
