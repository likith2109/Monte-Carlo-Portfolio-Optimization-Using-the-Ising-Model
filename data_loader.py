"""
Data loading and statistical preprocessing module for NIFTY 100 stocks.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict

def load_stock_data(filepath: str = 'data/nifty_100_constituents.csv') -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Loads price dataset containing individual constituent stocks and the NIFTY 100 Index.
    
    Returns:
        stock_prices: DataFrame of constituent stock closing prices indexed by Date.
        benchmark_prices: Series of NIFTY 100 Index closing prices indexed by Date.
        tickers: List of stock ticker symbols.
    """
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df.set_index('Date', inplace=True)
    
    benchmark_col = 'NIFTY100_INDEX'
    if benchmark_col in df.columns:
        benchmark_prices = df[benchmark_col].copy()
        stock_prices = df.drop(columns=[benchmark_col]).copy()
    else:
        raise ValueError(f"Benchmark column {benchmark_col} not found in dataset.")
        
    tickers = stock_prices.columns.tolist()
    return stock_prices, benchmark_prices, tickers

def compute_returns_and_moments(stock_prices: pd.DataFrame, benchmark_prices: pd.Series, annual_trading_days: int = 252) -> Dict:
    """
    Calculates logarithmic returns, expected returns, volatility, covariance, and correlation matrices.
    """
    # Daily logarithmic returns: r_t = ln(P_t / P_{t-1})
    stock_returns = np.log(stock_prices / stock_prices.shift(1)).dropna()
    bench_returns = np.log(benchmark_prices / benchmark_prices.shift(1)).dropna()
    
    # Statistical moments
    mean_daily = stock_returns.mean()
    std_daily = stock_returns.std()
    var_daily = stock_returns.var()
    
    # Annualized moments
    expected_returns = mean_daily * annual_trading_days
    annual_std = std_daily * np.sqrt(annual_trading_days)
    annual_var = var_daily * annual_trading_days
    
    # Covariance and correlation matrices
    cov_matrix_daily = stock_returns.cov()
    cov_matrix_annual = cov_matrix_daily * annual_trading_days
    corr_matrix = stock_returns.corr()
    
    # Benchmark stats
    bench_mean_daily = bench_returns.mean()
    bench_std_daily = bench_returns.std()
    bench_ann_return = bench_mean_daily * annual_trading_days
    bench_ann_vol = bench_std_daily * np.sqrt(annual_trading_days)
    
    summary_df = pd.DataFrame({
        'Mean_Daily_Return_%': mean_daily * 100,
        'Daily_Std_%': std_daily * 100,
        'Annualized_Return_%': expected_returns * 100,
        'Annualized_Volatility_%': annual_std * 100,
        'Annualized_Variance': annual_var
    })
    
    return {
        'stock_returns': stock_returns,
        'bench_returns': bench_returns,
        'expected_returns': expected_returns,
        'annual_std': annual_std,
        'cov_matrix_annual': cov_matrix_annual,
        'corr_matrix': corr_matrix,
        'summary_df': summary_df,
        'bench_stats': {
            'ann_return': bench_ann_return,
            'ann_vol': bench_ann_vol,
            'cumulative_return': (benchmark_prices.iloc[-1] - benchmark_prices.iloc[0]) / benchmark_prices.iloc[0]
        }
    }

if __name__ == '__main__':
    prices, bench, tickers = load_stock_data()
    stats = compute_returns_and_moments(prices, bench)
    print(f"Loaded {len(tickers)} stocks over {len(prices)} trading sessions.")
    print("Summary head:")
    print(stats['summary_df'].head())
