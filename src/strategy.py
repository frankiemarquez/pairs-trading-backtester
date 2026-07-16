"""
strategy.py

Turns the cointegration spread into trading signals using a ROLLING
z-score, not a full-sample z-score. This distinction matters a lot in
practice: using the full-sample mean/std to generate signals leaks future
information into the past (lookahead bias) and will make a backtest look
far better than the strategy could ever perform live. Every value used to
generate a signal at time t is computed only from data available up to
time t.

Signal logic (classic pairs-trading rule):
  z > +entry_z   -> spread too high  -> short B, long A  (short the spread)
  z < -entry_z   -> spread too low   -> long B, short A   (long the spread)
  |z| < exit_z   -> close position (spread has reverted)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class StrategyParams:
    lookback: int = 20       # rolling window (trading days) for mean/std
    entry_z: float = 2.0     # enter when |z-score| exceeds this
    exit_z: float = 0.5      # exit when |z-score| falls below this
    stop_z: float = 4.0      # hard stop: exit if spread blows out further


def generate_signals(spread: pd.Series, params: StrategyParams) -> pd.DataFrame:
    """
    Computes rolling z-score of the spread and converts it into a discrete
    position series in {-1, 0, +1} representing "spread position":
        +1  = long the spread  (long B leg equivalent, short A leg equivalent)
        -1  = short the spread
         0  = flat

    Returns a DataFrame with columns: spread, zscore, position.
    """
    rolling_mean = spread.rolling(params.lookback).mean()
    rolling_std = spread.rolling(params.lookback).std()
    zscore = (spread - rolling_mean) / rolling_std

    current = 0

    z_vals = zscore.to_numpy()
    pos_vals = np.zeros(len(z_vals), dtype=int)

    for i in range(len(z_vals)):
        z = z_vals[i]
        if np.isnan(z):
            pos_vals[i] = 0
            continue

        if current == 0:
            if z > params.entry_z:
                current = -1  # spread too high -> short it
            elif z < -params.entry_z:
                current = 1   # spread too low -> long it
        else:
            # exit on reversion or hard stop
            if abs(z) < params.exit_z or abs(z) > params.stop_z:
                current = 0

        pos_vals[i] = current

    position = pd.Series(pos_vals, index=spread.index)

    return pd.DataFrame({"spread": spread, "zscore": zscore, "position": position})
