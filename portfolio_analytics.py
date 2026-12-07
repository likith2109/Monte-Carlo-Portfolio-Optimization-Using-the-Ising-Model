"""
Portfolio Analytics, Optimization, and Comparative Performance Module.
Calculates weights, risk-adjusted returns, Sharpe ratios, drawdowns, and benchmark comparisons.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, List, Tuple

def optimize_weights_among_selected(selected_indices: np.ndarray, expected_returns: np.ndarray, 
                                   cov_matrix: np.ndarray, risk_free_rate: float = 0.065, 
                                   max_weight: float = 0.25) -> np.ndarray:
    """
    Optimizes portfolio weights among the selected subset of assets to maximize Sharpe Ratio
    under constraints: sum(w_i) = 1, 0 <= w_i <= max_weight.
    """
    k = len(selected_indices)
    if k == 0:
        return np.array([])
    if k == 1:
        return np.array([1.0])
        
    sub_mu = expected_returns[selected_indices]
    sub_cov = cov_matrix[np.ix_(selected_indices, selected_indices)]
    
    # Objective function: Negative Sharpe Ratio
    def neg_sharpe(w):
        p_ret = np.dot(w, sub_mu)
        p_vol = np.sqrt(np.dot(w, np.dot(sub_cov, w)))
        if p_vol < 1e-8:
            return 1e6
        return -(p_ret - risk_free_rate) / p_vol
        
    # Initial guess: equal weighting
    w0 = np.ones(k) / k
    bounds = tuple((0.0, max_weight) for _ in range(k))
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    res = minimize(neg_sharpe, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    if res.success:
        return res.x
    else:
        # Fallback to inverse volatility if SLSQP fails
        inv_vol = 1.0 / np.sqrt(np.diag(sub_cov))
        return inv_vol / np.sum(inv_vol)

def calculate_portfolio_metrics(weights: np.ndarray, selected_tickers: List[str],
                                expected_returns: pd.Series, cov_matrix: pd.DataFrame,
                                daily_returns: pd.DataFrame, risk_free_rate: float = 0.065) -> Dict:
    """
    Calculates expected return, variance, volatility, Sharpe ratio, and backtested daily performance.
    """
    sub_mu = expected_returns[selected_tickers].values
    sub_cov = cov_matrix.loc[selected_tickers, selected_tickers].values
    
    port_exp_return = float(np.dot(weights, sub_mu))
    port_var = float(np.dot(weights, np.dot(sub_cov, weights)))
    port_vol = float(np.sqrt(port_var))
    sharpe_ratio = float((port_exp_return - risk_free_rate) / port_vol) if port_vol > 0 else 0.0
    
    # Daily backtested returns
    sub_returns = daily_returns[selected_tickers]
    daily_port_returns = sub_returns.dot(weights)
    
    # Cumulative wealth (compounded)
    # Using exp(cumsum(log_returns))
    cumulative_returns = np.exp(daily_port_returns.cumsum())
    cum_total_return = float(cumulative_returns.iloc[-1] - 1.0)
    
    # Maximum Drawdown
    running_max = cumulative_returns.cummax()
    drawdowns = (cumulative_returns - running_max) / running_max
    max_drawdown = float(drawdowns.min())
    
    return {
        'weights': dict(zip(selected_tickers, weights)),
        'expected_return': port_exp_return,
        'variance': port_var,
        'volatility': port_vol,
        'sharpe_ratio': sharpe_ratio,
        'cumulative_total_return': cum_total_return,
        'max_drawdown': max_drawdown,
        'daily_returns': daily_port_returns,
        'cumulative_series': cumulative_returns
    }

def evaluate_comparative_portfolios(best_binary: np.ndarray, tickers: List[str],
                                    expected_returns: pd.Series, cov_matrix: pd.DataFrame,
                                    daily_returns: pd.DataFrame, bench_returns: pd.Series,
                                    risk_free_rate: float = 0.065, max_weight: float = 0.25,
                                    seed: int = 42) -> Dict:
    """
    Evaluates:
    1. Ising Monte Carlo Optimized Portfolio
    2. Universe Equal-Weight Portfolio (1/N across all stocks)
    3. Uploaded NIFTY 100 Benchmark
    4. Random Portfolio (random subset of K stocks)
    """
    N = len(tickers)
    selected_indices = np.where(best_binary == 1)[0]
    selected_tickers = [tickers[i] for i in selected_indices]
    
    # 1. Ising Optimized Portfolio
    opt_weights = optimize_weights_among_selected(
        selected_indices, expected_returns.values, cov_matrix.values, risk_free_rate, max_weight
    )
    opt_metrics = calculate_portfolio_metrics(
        opt_weights, selected_tickers, expected_returns, cov_matrix, daily_returns, risk_free_rate
    )
    
    # 2. Equal Weight Portfolio (All Universe)
    eq_weights = np.ones(N) / N
    eq_metrics = calculate_portfolio_metrics(
        eq_weights, tickers, expected_returns, cov_matrix, daily_returns, risk_free_rate
    )
    
    # 3. Random Portfolio
    np.random.seed(seed)
    K = len(selected_indices) if len(selected_indices) > 0 else 10
    rand_indices = np.random.choice(N, size=K, replace=False)
    rand_tickers = [tickers[i] for i in rand_indices]
    rand_weights = np.ones(K) / K
    rand_metrics = calculate_portfolio_metrics(
        rand_weights, rand_tickers, expected_returns, cov_matrix, daily_returns, risk_free_rate
    )
    
    # 4. Uploaded NIFTY 100 Benchmark
    bench_cum = np.exp(bench_returns.cumsum())
    bench_ann_ret = float(bench_returns.mean() * 252)
    bench_ann_vol = float(bench_returns.std() * np.sqrt(252))
    bench_sharpe = float((bench_ann_ret - risk_free_rate) / bench_ann_vol) if bench_ann_vol > 0 else 0.0
    bench_running_max = bench_cum.cummax()
    bench_drawdown = float(((bench_cum - bench_running_max) / bench_running_max).min())
    
    bench_metrics = {
        'expected_return': bench_ann_ret,
        'variance': bench_ann_vol**2,
        'volatility': bench_ann_vol,
        'sharpe_ratio': bench_sharpe,
        'cumulative_total_return': float(bench_cum.iloc[-1] - 1.0),
        'max_drawdown': bench_drawdown,
        'daily_returns': bench_returns,
        'cumulative_series': bench_cum
    }
    
    comparison_table = pd.DataFrame([
        {
            'Portfolio': 'Ising MC Optimized',
            'Selected Assets': len(selected_tickers),
            'Annualized Return (%)': opt_metrics['expected_return'] * 100,
            'Annualized Volatility (%)': opt_metrics['volatility'] * 100,
            'Sharpe Ratio': opt_metrics['sharpe_ratio'],
            '6-Month Cumulative Return (%)': opt_metrics['cumulative_total_return'] * 100,
            'Max Drawdown (%)': opt_metrics['max_drawdown'] * 100
        },
        {
            'Portfolio': 'Equal-Weight (All Universe)',
            'Selected Assets': N,
            'Annualized Return (%)': eq_metrics['expected_return'] * 100,
            'Annualized Volatility (%)': eq_metrics['volatility'] * 100,
            'Sharpe Ratio': eq_metrics['sharpe_ratio'],
            '6-Month Cumulative Return (%)': eq_metrics['cumulative_total_return'] * 100,
            'Max Drawdown (%)': eq_metrics['max_drawdown'] * 100
        },
        {
            'Portfolio': 'Random Portfolio (K Stocks)',
            'Selected Assets': K,
            'Annualized Return (%)': rand_metrics['expected_return'] * 100,
            'Annualized Volatility (%)': rand_metrics['volatility'] * 100,
            'Sharpe Ratio': rand_metrics['sharpe_ratio'],
            '6-Month Cumulative Return (%)': rand_metrics['cumulative_total_return'] * 100,
            'Max Drawdown (%)': rand_metrics['max_drawdown'] * 100
        },
        {
            'Portfolio': 'NIFTY 100 Benchmark (Uploaded)',
            'Selected Assets': 100,
            'Annualized Return (%)': bench_metrics['expected_return'] * 100,
            'Annualized Volatility (%)': bench_metrics['volatility'] * 100,
            'Sharpe Ratio': bench_metrics['sharpe_ratio'],
            '6-Month Cumulative Return (%)': bench_metrics['cumulative_total_return'] * 100,
            'Max Drawdown (%)': bench_metrics['max_drawdown'] * 100
        }
    ]).set_index('Portfolio')
    
    return {
        'optimized': opt_metrics,
        'equal_weight': eq_metrics,
        'random': rand_metrics,
        'benchmark': bench_metrics,
        'comparison_table': comparison_table,
        'selected_tickers': selected_tickers
    }
