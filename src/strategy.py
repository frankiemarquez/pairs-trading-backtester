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

Risk exits:
  stop_z           -> exit if the spread moves stop_z standard deviations away
                      from the mean, measured with the mean and std FROZEN at
                      entry (see note below).
  max_holding_days -> exit if a trade has been open this long without
                      reverting. A natural choice is 2-3x the spread's
                      half-life.

After a stop or a time exit, the strategy does not re-enter until |z| has
come back inside entry_z. Without that, a stop fires, the position goes
flat, and the next bar re-enters the same losing trade because |z| is still
past entry_z, paying costs twice for nothing.

Why the stop uses entry-frozen statistics: a rolling z-score that includes
the current point is bounded. With a window of n points, |z| can never
exceed (n - 1) / sqrt(n), which is 2.85 for n=10, 3.61 for n=15 and 4.25
for n=20. So a stop at |rolling z| > 4 can never fire for lookbacks of 17
or less. Measuring the move against the mean and std at entry has no such
cap, and it is closer to what a stop is for: "the spread has moved this far
against me since I put the trade on".
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class StrategyParams:
    lookback: int = 20       # rolling window (trading days) for mean/std
    entry_z: float = 2.0     # enter when |z-score| exceeds this
    exit_z: float = 0.5      # exit when |z-score| falls below this
    stop_z: float = 4.0      # hard stop, in entry-frozen standard deviations
    max_holding_days: Optional[int] = None  # time stop; None disables it


def rolling_zscore(spread: pd.Series, lookback: int,
                   warmup_spread: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Rolling mean, std and z-score of the spread. If `warmup_spread` (the
    spread from the period just before) is given, its last `lookback` points
    seed the window so the z-score exists from the first day of `spread`
    instead of only after `lookback` days. Only past data is ever used.
    """
    full = spread
    if warmup_spread is not None and len(warmup_spread) > 0:
        full = pd.concat([warmup_spread.iloc[-lookback:], spread])
    mean = full.rolling(lookback).mean()
    std = full.rolling(lookback).std()
    z = (full - mean) / std
    out = pd.DataFrame({"mean": mean, "std": std, "zscore": z})
    return out.loc[spread.index]


def generate_signals(spread: pd.Series, params: StrategyParams,
                     warmup_spread: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Computes rolling z-score of the spread and converts it into a discrete
    position series in {-1, 0, +1} representing "spread position":
        +1  = long the spread  (long B leg equivalent, short A leg equivalent)
        -1  = short the spread
         0  = flat

    Returns a DataFrame with columns: spread, zscore, position, exit_reason.
    exit_reason is "", "revert", "stop" or "time" on the bar a trade closes.
    """
    stats = rolling_zscore(spread, params.lookback, warmup_spread)
    z_vals = stats["zscore"].to_numpy()
    s_vals = spread.to_numpy()

    n = len(z_vals)
    pos_vals = np.zeros(n, dtype=int)
    reasons = np.full(n, "", dtype=object)

    current = 0
    days_held = 0
    blocked = False            # set after a stop/time exit until |z| < entry_z
    entry_mean = entry_std = np.nan

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            pos_vals[i] = current
            if current != 0:
                days_held += 1
            continue

        if current == 0:
            if blocked and abs(z) < params.entry_z:
                blocked = False
            if not blocked and abs(z) > params.entry_z:
                current = -1 if z > 0 else 1
                days_held = 0
                entry_mean = stats["mean"].iat[i]
                entry_std = stats["std"].iat[i]
        else:
            days_held += 1
            z_entry = (s_vals[i] - entry_mean) / entry_std if entry_std > 0 else 0.0
            if abs(z) < params.exit_z:
                current, reasons[i] = 0, "revert"
            elif -current * z_entry > params.stop_z:  # moved further against us
                current, reasons[i], blocked = 0, "stop", True
            elif params.max_holding_days is not None and days_held >= params.max_holding_days:
                current, reasons[i], blocked = 0, "time", True

        pos_vals[i] = current

    return pd.DataFrame({
        "spread": spread,
        "zscore": stats["zscore"],
        "position": pd.Series(pos_vals, index=spread.index),
        "exit_reason": pd.Series(reasons, index=spread.index),
    })
