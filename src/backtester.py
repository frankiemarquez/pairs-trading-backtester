"""
backtester.py

Converts the spread position series into an actual two-leg P&L series and
applies realistic frictions: per-trade transaction costs (commission +
slippage, expressed in bps) charged whenever the position changes, and an
optional borrow fee on the short leg.

Position convention (see strategy.py):
  +1 = long the spread  -> long 1 share of B, short `hedge_ratio` shares of A
  -1 = short the spread -> short 1 share of B, long `hedge_ratio` shares of A
   0 = flat

The hedge ratio comes from an OLS regression of price levels
(B = beta * A + alpha), so it is a SHARE ratio, not a dollar ratio. The P&L
of one unit of spread is therefore

    dPnL_t = position_{t-1} * (dB_t - beta * dA_t)

To turn that into a return we divide by the gross notional of the position,
B_{t-1} + |beta| * A_{t-1}, so a full position always has gross exposure
1.0 (0.5-ish per leg, depending on prices). Equivalently, the dollar weights
on each leg's percentage return are

    w_B =  position * B / (B + |beta| * A)
    w_A = -position * beta * A / (B + |beta| * A)

An earlier version applied the share ratio directly to percentage returns
(w_B = position, w_A = -beta * position). That only matches the spread you
actually tested for cointegration when A and B happen to trade at the same
price, and it ran at a gross exposure of (1 + beta) instead of 1.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestParams:
    hedge_ratio: float
    transaction_cost_bps: float = 5.0   # cost per unit of gross notional traded, in bps
    borrow_cost_bps_annual: float = 0.0  # annual fee on the short leg's notional, in bps
    capital: float = 100_000.0          # starting capital; a full position is 1x gross


def leg_weights(prices: pd.DataFrame, position: pd.Series, hedge_ratio) -> pd.DataFrame:
    """
    Dollar weights of each leg (as a fraction of capital) for a given spread
    position, using the prices on the same row. Gross exposure is 1.0 when
    position is +/-1. hedge_ratio may be a number or a per-day Series.
    """
    gross = prices["B"] + abs(hedge_ratio) * prices["A"]
    w_b = position * prices["B"] / gross
    w_a = -position * hedge_ratio * prices["A"] / gross
    return pd.DataFrame({"w_A": w_a, "w_B": w_b}, index=prices.index)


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

    # The position decided at the close of t (using info up to t) is held over
    # t -> t+1, so weights are set from yesterday's position and yesterday's
    # prices. This is what prevents lookahead bias.
    # A walk-forward strategy passes a per-day hedge ratio in signals; each
    # trade keeps the ratio it was opened with. Otherwise use the fixed one.
    hedge = params.hedge_ratio
    if "hedge_ratio" in signals.columns:
        hedge = signals["hedge_ratio"].reindex(df.index).ffill().fillna(params.hedge_ratio)
    weights = leg_weights(df[["A", "B"]], df["position"], hedge).shift(1).fillna(0)

    gross_return = weights["w_B"] * ret_b + weights["w_A"] * ret_a

    # Transaction costs: a full entry or exit trades 1.0 of gross notional
    # (both legs together), charged on the day the trade happens.
    turnover = df["position"].diff().abs().fillna(df["position"].abs())
    cost = turnover * (params.transaction_cost_bps / 10_000)

    # Borrow fee on whichever leg is short, accrued daily.
    short_notional = weights["w_A"].clip(upper=0).abs() + weights["w_B"].clip(upper=0).abs()
    borrow = short_notional * (params.borrow_cost_bps_annual / 10_000) / 252

    net_return = gross_return - cost - borrow

    equity = (1 + net_return).cumprod() * params.capital

    return pd.DataFrame({
        "position": df["position"],
        "w_A": weights["w_A"],
        "w_B": weights["w_B"],
        "gross_return": gross_return,
        "cost": cost + borrow,
        "net_return": net_return,
        "equity": equity,
    })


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
