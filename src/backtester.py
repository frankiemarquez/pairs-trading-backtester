"""
backtester.py

Converts the spread position series into an actual two-leg P&L series and
applies realistic frictions: per-trade transaction costs (commission +
slippage, expressed in bps) charged whenever the position changes.

Position convention (see strategy.py):
  +1 = long the spread  -> long 1 unit of B, short `hedge_ratio` units of A
  -1 = short the spread -> short 1 unit of B, long `hedge_ratio` units of A
   0 = flat

P&L is computed from daily log returns of each leg, dollar-neutral at
each rebalance, which is the standard convention for spread trades.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestParams:
    hedge_ratio: float
    transaction_cost_bps: float = 5.0   # cost per unit notional traded, in bps
    capital_per_leg: float = 100_000.0  # notional allocated to each leg at full position


def run_backtest(prices: pd.DataFrame, signals: pd.DataFrame, params: BacktestParams) -> pd.DataFrame:
    """
    prices: DataFrame with columns ['A', 'B']
    signals: DataFrame with column ['position'] (from strategy.generate_signals),
             aligned to the same index as `prices`.

    Returns a DataFrame with daily strategy returns, cumulative equity,
    and the position series, ready for metrics.py.
    """
    df = prices.copy()
    df["position"] = signals["position"].reindex(df.index).fillna(0)

    ret_a = df["A"].pct_change().fillna(0)
    ret_b = df["B"].pct_change().fillna(0)

    # position is decided using info up to t; it is applied to the return
    # realized from t -> t+1, so shift by 1 to prevent lookahead bias.
    position_lagged = df["position"].shift(1).fillna(0)

    # Dollar-neutral spread return: long/short B vs hedge_ratio * A
    leg_b_weight = position_lagged
    leg_a_weight = -position_lagged * params.hedge_ratio

    gross_return = leg_b_weight * ret_b + leg_a_weight * ret_a

    # Transaction costs charged on notional traded whenever position changes
    position_change = df["position"].diff().abs().fillna(0)
    turnover = position_change * (1 + params.hedge_ratio)  # both legs traded
    cost = turnover * (params.transaction_cost_bps / 10_000)

    net_return = gross_return - cost

    equity = (1 + net_return).cumprod() * params.capital_per_leg

    result = pd.DataFrame({
        "position": df["position"],
        "gross_return": gross_return,
        "cost": cost,
        "net_return": net_return,
        "equity": equity,
    })
    return result


def train_test_split_walk_forward(prices: pd.DataFrame, train_frac: float = 0.6):
    """
    Splits price history into an in-sample (train) period, used to test
    cointegration and estimate the hedge ratio, and an out-of-sample
    (test) period, used to evaluate the strategy honestly. This mirrors
    how you'd actually deploy the strategy: fit on the past, trade on data
    the fitting procedure never saw.
    """
    n = len(prices)
    split_idx = int(n * train_frac)
    train = prices.iloc[:split_idx]
    test = prices.iloc[split_idx:]
    return train, test


def train_val_test_split(prices: pd.DataFrame, train_frac: float = 0.5, val_frac: float = 0.25):
    """
    Three-way split so parameter tuning never touches the final test set:
      - train: fit cointegration / hedge ratio
      - validation: tune strategy hyperparameters (lookback, entry/exit z)
      - test: touched exactly once, to report final honest performance

    Tuning hyperparameters directly on the "out-of-sample" set and then
    reporting performance on that same set is a common way backtests lie
    -- it's leakage through the back door. This split exists to prevent
    that mistake.
    """
    n = len(prices)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train = prices.iloc[:train_end]
    val = prices.iloc[train_end:val_end]
    test = prices.iloc[val_end:]
    return train, val, test
