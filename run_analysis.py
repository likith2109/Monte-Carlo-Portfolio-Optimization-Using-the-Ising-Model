"""
End-to-end Execution Script for Monte Carlo-Based Portfolio Optimization Using the Ising Model.
Runs statistical analysis, Metropolis simulation, portfolio optimization, and visualization generation.
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_stock_data, compute_returns_and_moments
from src.ising_model import IsingPortfolioModel
from src.monte_carlo import MetropolisMonteCarlo
from src.portfolio_analytics import evaluate_comparative_portfolios
from src.visualizations import generate_all_visualizations

def main():
    print("=" * 78)
    print("  MONTE CARLO-BASED PORTFOLIO OPTIMIZATION USING THE ISING MODEL")
    print("  A Statistical Mechanics Approach to Financial Asset Allocation (NIFTY 100)")
    print("=" * 78)
    
    # 1. Load and Inspect Data
    print("\n[Step 1] Loading Dataset & Computing Statistical Moments...")
    stock_prices, benchmark_prices, tickers = load_stock_data('data/nifty_100_constituents.csv')
    print(f"-> Successfully loaded {len(tickers)} NIFTY 100 constituent stocks across {len(stock_prices)} trading days.")
    print(f"-> Date timeline: {stock_prices.index[0].strftime('%d-%b-%Y')} to {stock_prices.index[-1].strftime('%d-%b-%Y')}")
    
    stats = compute_returns_and_moments(stock_prices, benchmark_prices)
    summary_df = stats['summary_df']
    print("\nTop 5 Highest Expected Return Stocks (Annualized):")
    print(summary_df.sort_values(by='Annualized_Return_%', ascending=False)[['Annualized_Return_%', 'Annualized_Volatility_%']].head(5).to_string())
    
    print("\nTop 5 Lowest Volatility Stocks (Annualized):")
    print(summary_df.sort_values(by='Annualized_Volatility_%', ascending=True)[['Annualized_Return_%', 'Annualized_Volatility_%']].head(5).to_string())
    
    # 2. Setup Ising Model
    print("\n[Step 2] Formulating Ising Hamiltonian Parameters...")
    TARGET_K = 10         # Target portfolio cardinality (10 stocks)
    RISK_AVERSION = 1.2   # Lambda: balance between return and variance
    PENALTY_GAMMA = 2.5   # Gamma: cardinality penalty multiplier
    
    ising_model = IsingPortfolioModel(
        expected_returns=stats['expected_returns'].values,
        cov_matrix=stats['cov_matrix_annual'].values,
        risk_aversion=RISK_AVERSION,
        cardinality=TARGET_K,
        penalty_gamma=PENALTY_GAMMA
    )
    print(f"-> Coupling Matrix J dimensions: {ising_model.J.shape}")
    print(f"-> Magnetic Field Vector h length: {len(ising_model.h)}")
    print(f"-> Energy Offset constant E0: {ising_model.offset:.4f}")
    
    # 3. Metropolis Monte Carlo Simulation
    print("\n[Step 3] Running Metropolis Monte Carlo Simulation with Simulated Annealing...")
    INITIAL_TEMP = 8.0
    COOLING_RATE = 0.9993
    ITERATIONS = 12000
    
    mc = MetropolisMonteCarlo(
        model=ising_model,
        initial_temp=INITIAL_TEMP,
        cooling_rate=COOLING_RATE,
        min_temp=0.001,
        seed=42
    )
    mc_results = mc.run_simulation(iterations=ITERATIONS)
    print(f"-> Initial Energy: {mc_results['energy_history'][0]:.4f}")
    print(f"-> Ground State Minimum Energy: {mc_results['best_energy']:.4f}")
    print(f"-> Selected Assets Count: {mc_results['selected_count']} (Target K = {TARGET_K})")
    
    selected_indices = np.where(mc_results['best_binary'] == 1)[0]
    selected_tickers = [tickers[i] for i in selected_indices]
    print(f"-> Selected Tickers: {', '.join(selected_tickers)}")
    
    # 4. Portfolio Optimization & Evaluation
    print("\n[Step 4] Optimizing Portfolio Weights & Evaluating Benchmarks...")
    eval_results = evaluate_comparative_portfolios(
        best_binary=mc_results['best_binary'],
        tickers=tickers,
        expected_returns=stats['expected_returns'],
        cov_matrix=stats['cov_matrix_annual'],
        daily_returns=stats['stock_returns'],
        bench_returns=stats['bench_returns'],
        risk_free_rate=0.065,
        max_weight=0.25,
        seed=42
    )
    
    print("\n" + "=" * 78)
    print("                    PORTFOLIO PERFORMANCE COMPARISON TABLE")
    print("=" * 78)
    print(eval_results['comparison_table'].to_string())
    print("=" * 78)
    
    print("\nOptimized Portfolio Asset Allocation Weights:")
    opt_weights_df = pd.DataFrame(
        list(eval_results['optimized']['weights'].items()), 
        columns=['Ticker', 'Weight']
    ).sort_values(by='Weight', ascending=False)
    opt_weights_df['Weight_%'] = (opt_weights_df['Weight'] * 100).round(2)
    print(opt_weights_df.to_string(index=False))
    
    # 5. Visualizations
    print("\n[Step 5] Generating All 8 Professional Visualizations...")
    generated_charts = generate_all_visualizations(
        stock_prices=stock_prices,
        benchmark_prices=benchmark_prices,
        stats=stats,
        mc_results=mc_results,
        eval_results=eval_results,
        output_dir='figures'
    )
    for c in generated_charts:
        print(f"   [+] Saved figure: {c}")
        
    print("\n-> All calculations, Monte Carlo simulations, and figures completed successfully!")

if __name__ == '__main__':
    main()
