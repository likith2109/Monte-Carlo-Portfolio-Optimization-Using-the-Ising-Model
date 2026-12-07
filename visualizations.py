"""
Visualization Module for Portfolio Optimization using the Ising Model.
Generates 8 academic-grade charts and saves them to the figures/ directory.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
from typing import Dict, List

# Setup visual styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

def ensure_figures_dir(output_dir: str = 'figures') -> str:
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def plot_stock_price_trends(stock_prices: pd.DataFrame, benchmark_prices: pd.Series, 
                            output_dir: str = 'figures') -> str:
    """1. Normalized stock price trends (Base = 100)."""
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    norm_stocks = (stock_prices / stock_prices.iloc[0]) * 100.0
    norm_bench = (benchmark_prices / benchmark_prices.iloc[0]) * 100.0
    
    for col in norm_stocks.columns:
        ax.plot(norm_stocks.index, norm_stocks[col], alpha=0.35, linewidth=1.0, color='gray')
    
    # Highlight benchmark
    ax.plot(norm_bench.index, norm_bench, color='#d9534f', linewidth=2.5, label='NIFTY 100 Benchmark (Uploaded)')
    
    # Highlight top 3 and bottom 3 performers for clarity
    final_returns = norm_stocks.iloc[-1].sort_values()
    top_stocks = final_returns.tail(3).index
    bot_stocks = final_returns.head(2).index
    
    colors = ['#2ca02c', '#1f77b4', '#9467bd']
    for idx, col in enumerate(top_stocks):
        ax.plot(norm_stocks.index, norm_stocks[col], linewidth=1.8, color=colors[idx], label=f'Leader: {col} ({final_returns[col]-100:+.1f}%)')
        
    ax.set_title('NIFTY 100 Normalized Asset Price Trajectories (Base = 100)', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Date', fontsize=11, fontweight='semibold')
    ax.set_ylabel('Normalized Price Level (INR)', fontsize=11, fontweight='semibold')
    ax.legend(loc='upper left', frameon=True, framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, '01_stock_price_trends.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_daily_returns_distribution(stock_returns: pd.DataFrame, bench_returns: pd.Series, 
                                    output_dir: str = 'figures') -> str:
    """2. Daily returns distribution (Histogram + KDE + Gaussian Fit)."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    all_stock_returns = stock_returns.values.flatten()
    sns.histplot(all_stock_returns, bins=60, kde=True, stat="density", color='#337ab7', 
                 alpha=0.45, label='Constituent Stocks Return Distribution', ax=ax)
    
    # Fit normal distribution
    mu, std = norm.fit(all_stock_returns)
    xmin, xmax = ax.get_xlim()
    x = np.linspace(xmin, xmax, 200)
    p = norm.pdf(x, mu, std)
    ax.plot(x, p, 'r--', linewidth=2.0, label=f'Gaussian Fit ($\\mu={mu*100:.2f}\\%, \\sigma={std*100:.2f}\\%$)')
    
    # Benchmark KDE
    sns.kdeplot(bench_returns, color='#d9534f', linewidth=2.2, label='NIFTY 100 Benchmark Density', ax=ax)
    
    ax.axvline(0, color='black', linestyle=':', alpha=0.7)
    ax.set_title('Empirical Distribution of Daily Log Returns vs. Normal Distribution', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Daily Logarithmic Return', fontsize=11, fontweight='semibold')
    ax.set_ylabel('Probability Density', fontsize=11, fontweight='semibold')
    ax.legend(frameon=True, framealpha=0.9, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, '02_daily_returns_distribution.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_correlation_heatmap(corr_matrix: pd.DataFrame, output_dir: str = 'figures') -> str:
    """3. Correlation matrix heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmin=-0.2, vmax=1.0, center=0.3,
                square=True, linewidths=.5, cbar_kws={"shrink": .8, "label": "Pearson Correlation Coefficient ($\\rho$)"}, ax=ax)
    
    ax.set_title('Cross-Asset Pearson Correlation Heatmap ($J_{ij}$ Interaction Basis)', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, '03_correlation_heatmap.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_energy_convergence(mc_results: Dict, output_dir: str = 'figures') -> str:
    """4. Monte Carlo Energy Convergence graph."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, dpi=300, gridspec_kw={'height_ratios': [2.5, 1]})
    
    steps = mc_results['step_history']
    energies = mc_results['energy_history']
    temps = mc_results['temp_history']
    
    ax1.plot(steps, energies, color='#1f77b4', linewidth=1.2, label='Current Energy $E(\\vec{\\sigma})$')
    
    # Cumulative minimum energy (ground state trajectory)
    cum_min_energy = np.minimum.accumulate(energies)
    ax1.plot(steps, cum_min_energy, color='#2ca02c', linewidth=2.2, label='Ground State Envelope $E_{\\min}$')
    
    ax1.set_ylabel('Ising Hamiltonian Energy $\\mathcal{H}(\\vec{\\sigma})$', fontsize=11, fontweight='semibold')
    ax1.set_title('Metropolis Monte Carlo Simulated Annealing Energy Convergence', fontsize=14, fontweight='bold', pad=12)
    ax1.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=10)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    ax2.plot(steps, temps, color='#d9534f', linewidth=1.5, label='Temperature Schedule $T(t)$')
    ax2.set_xlabel('Monte Carlo Iteration Step', fontsize=11, fontweight='semibold')
    ax2.set_ylabel('Temperature $T$', fontsize=11, fontweight='semibold')
    ax2.legend(loc='upper right', frameon=True, framealpha=0.9, fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, '04_energy_convergence.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_risk_vs_return(expected_returns: pd.Series, annual_std: pd.Series, 
                        eval_results: Dict, output_dir: str = 'figures') -> str:
    """5. Portfolio Risk vs. Return (Markowitz Bullet)."""
    fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
    
    # Individual assets scatter
    ax.scatter(annual_std * 100, expected_returns * 100, color='#7f7f7f', alpha=0.55, 
               s=55, edgecolors='black', label='Individual NIFTY 100 Assets')
    
    for ticker in expected_returns.index:
        ax.annotate(ticker, (annual_std[ticker]*100 + 0.3, expected_returns[ticker]*100), fontsize=7.5, alpha=0.7)
        
    # Highlight Portfolios
    p_opt = eval_results['optimized']
    p_eq = eval_results['equal_weight']
    p_rand = eval_results['random']
    p_bench = eval_results['benchmark']
    
    ax.scatter(p_opt['volatility'] * 100, p_opt['expected_return'] * 100, 
               color='#2ca02c', s=280, marker='*', edgecolors='black', zorder=5,
               label=f"Ising MC Optimal (SR: {p_opt['sharpe_ratio']:.2f})")
    
    ax.scatter(p_eq['volatility'] * 100, p_eq['expected_return'] * 100, 
               color='#1f77b4', s=130, marker='D', edgecolors='black', zorder=5,
               label=f"Equal-Weight (SR: {p_eq['sharpe_ratio']:.2f})")
               
    ax.scatter(p_rand['volatility'] * 100, p_rand['expected_return'] * 100, 
               color='#ff7f0e', s=130, marker='^', edgecolors='black', zorder=5,
               label=f"Random Portfolio (SR: {p_rand['sharpe_ratio']:.2f})")
               
    ax.scatter(p_bench['volatility'] * 100, p_bench['expected_return'] * 100, 
               color='#d9534f', s=150, marker='o', edgecolors='black', zorder=5,
               label=f"NIFTY 100 Benchmark (SR: {p_bench['sharpe_ratio']:.2f})")
               
    ax.set_title('Risk vs. Expected Return Profile: Portfolios vs. Individual Assets', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Annualized Volatility (Risk $\\sigma_p$ %)', fontsize=11, fontweight='semibold')
    ax.set_ylabel('Annualized Expected Return ($\\mu_p$ %)', fontsize=11, fontweight='semibold')
    ax.legend(loc='lower left', frameon=True, framealpha=0.95, fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, '05_risk_vs_return.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_stock_allocation(weights_dict: Dict[str, float], output_dir: str = 'figures') -> str:
    """6. Optimized portfolio stock allocation chart (Donut Chart)."""
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    
    # Filter non-zero weights
    active_weights = {k: v for k, v in weights_dict.items() if v > 0.001}
    labels = list(active_weights.keys())
    values = [active_weights[k] * 100 for k in labels]
    
    colors = sns.color_palette('tab10', len(labels))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, autopct='%1.1f%%', startangle=140,
        colors=colors, pctdistance=0.75, wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
    )
    
    plt.setp(autotexts, size=9.5, weight="bold", color="white")
    plt.setp(texts, size=10, weight="semibold")
    
    ax.set_title(r'Ising Optimized Portfolio Asset Allocation ($\sum w_i = 100\%$)', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, '06_portfolio_allocation.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_portfolio_comparison_bars(comparison_table: pd.DataFrame, output_dir: str = 'figures') -> str:
    """7. Comparison of portfolio performance metrics (Grouped Bar Chart)."""
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    
    metrics = ['Annualized Return (%)', 'Annualized Volatility (%)', '6-Month Cumulative Return (%)']
    sub_df = comparison_table[metrics]
    
    x = np.arange(len(sub_df.index))
    width = 0.25
    
    rects1 = ax.bar(x - width, sub_df['Annualized Return (%)'], width, label='Annualized Return (%)', color='#2ca02c')
    rects2 = ax.bar(x, sub_df['Annualized Volatility (%)'], width, label='Annualized Volatility (%)', color='#d9534f')
    rects3 = ax.bar(x + width, sub_df['6-Month Cumulative Return (%)'], width, label='6-Month Cumulative Return (%)', color='#1f77b4')
    
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='semibold')
    ax.set_title('Cross-Portfolio Performance Comparison', fontsize=14, fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(sub_df.index, fontsize=9.5, fontweight='semibold')
    ax.legend(frameon=True, framealpha=0.9, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5, axis='y')
    
    # Add values on top of bars
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3 if height >= 0 else -10),
                        textcoords="offset points",
                        ha='center', va='bottom' if height >= 0 else 'top', fontsize=8, fontweight='bold')
                        
    plt.tight_layout()
    filepath = os.path.join(output_dir, '07_portfolio_comparison_bars.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def plot_cumulative_returns(eval_results: Dict, output_dir: str = 'figures') -> str:
    """8. Cumulative wealth trajectories over time (Growth of INR 10,000)."""
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
    
    initial_capital = 10000.0
    
    opt_wealth = eval_results['optimized']['cumulative_series'] * initial_capital
    eq_wealth = eval_results['equal_weight']['cumulative_series'] * initial_capital
    rand_wealth = eval_results['random']['cumulative_series'] * initial_capital
    bench_wealth = eval_results['benchmark']['cumulative_series'] * initial_capital
    
    dates = opt_wealth.index
    
    ax.plot(dates, opt_wealth, color='#2ca02c', linewidth=2.8, 
            label=f"Ising MC Optimal Portfolio (Final: ₹{opt_wealth.iloc[-1]:,.0f} | {eval_results['optimized']['cumulative_total_return']*100:+.2f}%)")
    ax.plot(dates, eq_wealth, color='#1f77b4', linewidth=2.0, linestyle='--', 
            label=f"Equal-Weight Universe (Final: ₹{eq_wealth.iloc[-1]:,.0f} | {eval_results['equal_weight']['cumulative_total_return']*100:+.2f}%)")
    ax.plot(dates, rand_wealth, color='#ff7f0e', linewidth=1.8, linestyle='-.', 
            label=f"Random Portfolio (Final: ₹{rand_wealth.iloc[-1]:,.0f} | {eval_results['random']['cumulative_total_return']*100:+.2f}%)")
    ax.plot(dates, bench_wealth, color='#d9534f', linewidth=2.2, 
            label=f"NIFTY 100 Benchmark (Final: ₹{bench_wealth.iloc[-1]:,.0f} | {eval_results['benchmark']['cumulative_total_return']*100:+.2f}%)")
            
    ax.axhline(initial_capital, color='black', linestyle=':', alpha=0.6, label='Initial Capital (₹10,000)')
    
    ax.set_title('Cumulative Capital Trajectory: Growth of ₹10,000 Investment Over 6 Months', fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel('Date', fontsize=11, fontweight='semibold')
    ax.set_ylabel('Portfolio Wealth (INR ₹)', fontsize=11, fontweight='semibold')
    ax.legend(loc='upper left', frameon=True, framealpha=0.9, fontsize=9.5)
    ax.grid(True, linestyle='--', alpha=0.5)
    
    # Format Y axis with comma thousands
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"₹{int(x):,}"))
    plt.tight_layout()
    
    filepath = os.path.join(output_dir, '08_cumulative_returns.png')
    fig.savefig(filepath)
    plt.close(fig)
    return filepath

def generate_all_visualizations(stock_prices: pd.DataFrame, benchmark_prices: pd.Series,
                                stats: Dict, mc_results: Dict, eval_results: Dict,
                                output_dir: str = 'figures') -> List[str]:
    """Generates and saves all 8 charts."""
    ensure_figures_dir(output_dir)
    generated = []
    generated.append(plot_stock_price_trends(stock_prices, benchmark_prices, output_dir))
    generated.append(plot_daily_returns_distribution(stats['stock_returns'], stats['bench_returns'], output_dir))
    generated.append(plot_correlation_heatmap(stats['corr_matrix'], output_dir))
    generated.append(plot_energy_convergence(mc_results, output_dir))
    generated.append(plot_risk_vs_return(stats['expected_returns'], stats['annual_std'], eval_results, output_dir))
    generated.append(plot_stock_allocation(eval_results['optimized']['weights'], output_dir))
    generated.append(plot_portfolio_comparison_bars(eval_results['comparison_table'], output_dir))
    generated.append(plot_cumulative_returns(eval_results, output_dir))
    return generated
