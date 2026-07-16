"""
data_loader.py

Provides price data for the pairs-trading backtest.

Two modes:
  1. simulate_cointegrated_pair() - generates a synthetic pair of price series
     that are cointegrated by construction (common stochastic trend + a
     stationary, mean-reverting spread + idiosyncratic noise). Useful for
     testing the strategy logic against a *known* ground truth.
  2. load_csv_pair(path_a, path_b) - loads two real price series from CSV
     files you provide (e.g. exported from your broker, Stooq, Yahoo Finance
     downloads, Quandl, etc.) so you can run the exact same pipeline on real
     market data. Expected CSV format: columns ["Date", "Close"].

Swap-in instructions for real data are in the README.
"""

import numpy as np
import pandas as pd


def simulate_cointegrated_pair(
    n_days: int = 1500,
    start_price_a: float = 100.0,
    hedge_ratio: float = 1.5,
    spread_mean: float = 0.0,
    spread_theta: float = 0.3,      # mean-reversion speed (Ornstein-Uhlenbeck)
    spread_sigma: float = 0.8,      # spread volatility
    common_trend_sigma: float = 0.9,
    common_drift: float = 0.03,
    noise_sigma: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulates two price series A and B such that:
        B = hedge_ratio * A + spread + idiosyncratic_noise
    where `spread` follows a mean-reverting Ornstein-Uhlenbeck process.

    This guarantees A and B are cointegrated by construction, which is
    exactly the property a pairs-trading strategy tries to exploit.

    Returns a DataFrame indexed by business day with columns ['A', 'B'].
    """
    rng = np.random.default_rng(seed)

    # Common stochastic trend (random walk with drift) that both assets share
    common_shocks = rng.normal(common_drift, common_trend_sigma, n_days)
    log_price_a = np.log(start_price_a) + np.cumsum(common_shocks) / 100

    # Stationary OU spread process: dS = theta*(mu - S)*dt + sigma*dW
    spread = np.zeros(n_days)
    spread[0] = spread_mean
    for t in range(1, n_days):
        d_spread = spread_theta * (spread_mean - spread[t - 1]) + spread_sigma * rng.normal()
        spread[t] = spread[t - 1] + d_spread / 10

    idiosyncratic_noise = rng.normal(0, noise_sigma, n_days)

    price_a = np.exp(log_price_a)
    price_b = hedge_ratio * price_a + spread + idiosyncratic_noise
    price_b = np.abs(price_b)  # guard against negative prices in edge cases

    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    df = pd.DataFrame({"A": price_a, "B": price_b}, index=dates)
    df.index.name = "Date"
    return df


def load_csv_pair(path_a: str, path_b: str, date_col: str = "Date", price_col: str = "Close") -> pd.DataFrame:
    """
    Loads two real price series from CSV files and aligns them by date.
    Expects each CSV to have at least [date_col, price_col] columns.
    """
    a = pd.read_csv(path_a, parse_dates=[date_col]).set_index(date_col)[price_col]
    b = pd.read_csv(path_b, parse_dates=[date_col]).set_index(date_col)[price_col]
    df = pd.concat([a.rename("A"), b.rename("B")], axis=1).dropna()
    df.index.name = "Date"
    return df


def load_yahoo_pair(ticker_a: str, ticker_b: str, start: str = "2015-01-01", end: str = None) -> pd.DataFrame:
    """
    Downloads daily adjusted close prices for two tickers from Yahoo Finance
    via yfinance, and aligns them into a single DataFrame with columns
    ['A', 'B']. Requires the yfinance package and an internet connection.

    ticker_a, ticker_b: e.g. "MSFT", "INTC"
    start, end: date strings "YYYY-MM-DD"; end defaults to today.
    """
    import yfinance as yf

    data = yf.download([ticker_a, ticker_b], start=start, end=end, progress=False, auto_adjust=True)

    if isinstance(data.columns, pd.MultiIndex):
        close_a = data["Close"][ticker_a]
        close_b = data["Close"][ticker_b]
    else:
        # yfinance sometimes returns a flat frame for a single-level download
        close_a = data["Close"]
        close_b = data["Close"]

    df = pd.concat([close_a.rename("A"), close_b.rename("B")], axis=1).dropna()
    df.index.name = "Date"
    return df
