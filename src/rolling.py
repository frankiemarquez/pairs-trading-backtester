"""
rolling.py

Rolling (walk-forward) cointegration.

The base pipeline tests cointegration once, on the train period, and trusts
that hedge ratio for the rest of time. Relationships between real assets
drift and break (MSFT/INTC is the example in this repo), so this module:

  1. Re-runs the Engle-Granger test on a trailing window every `step` days,
     giving a history of p-values, hedge ratios and half-lives. Each fit
     only uses data up to and including its own date, so the series can be
     used for trading without lookahead.
  2. Generates signals that use the most recent fit as of each day:
       - new trades are opened on the spread defined by the latest hedge
         ratio, and only while the latest test passes (if `gate` is on);
       - an open trade keeps the hedge ratio it was opened with until it
         closes, so it is always a position in one fixed spread, and
         refits never force a mid-trade rebalance;
       - optionally (`exit_on_fail`) an open trade is closed as soon as a
         refit says the relationship is no longer there.

A short window has little statistical power: a one-year window will fail
the test fairly often even for pairs that are cointegrated over a longer
horizon. That trade-off (react quickly vs. false alarms) is the main thing
to explore with the window length.
"""

from typing import Optional

import numpy as np
import pandas as pd

from cointegration import test_cointegration, half_life_of_mean_reversion
from strategy import StrategyParams


def rolling_cointegration(prices: pd.DataFrame, window: int = 252, step: int = 21) -> pd.DataFrame:
    """
    Engle-Granger test on each trailing `window` of prices, every `step` days.

    Returns a DataFrame indexed by fit date (the last day in each window) with
    columns hedge_ratio, intercept, pvalue, half_life.
    """
    rows = []
    for end in range(window, len(prices) + 1, step):
        sub = prices.iloc[end - window:end]
        res = test_cointegration(sub)
        rows.append({
            "date": sub.index[-1],
            "hedge_ratio": res.hedge_ratio,
            "intercept": res.intercept,
            "pvalue": res.engle_granger_pvalue,
            "half_life": half_life_of_mean_reversion(res.spread),
        })
    return pd.DataFrame(rows).set_index("date")


def walk_forward_signals(prices: pd.DataFrame, fits: pd.DataFrame, start: int, end: int,
                         params: StrategyParams, level: float = 0.05, gate: bool = True,
                         exit_on_fail: bool = False) -> pd.DataFrame:
    """
    Signals for rows [start, end) of `prices`, using rolling fits.

    prices: the full price history (columns A, B). Rows before `start` are
            only used as history for the z-score window and the fits.
    fits:   output of rolling_cointegration on the same price history.

    On each day the latest fit dated on or before that day is in force. The
    z-score uses the last `lookback` days of the spread defined by the fit in
    force (or by the open trade's own hedge ratio while a trade is open).
    Exit reasons are as in strategy.generate_signals, plus "broken" when
    exit_on_fail closes a trade.
    """
    A = prices["A"].to_numpy()
    B = prices["B"].to_numpy()
    fit_pos = prices.index.get_indexer(fits.index)
    f_beta = fits["hedge_ratio"].to_numpy()
    f_c = fits["intercept"].to_numpy()
    f_p = fits["pvalue"].to_numpy()

    lb = params.lookback
    n = end - start
    pos = np.zeros(n, dtype=int)
    zs = np.full(n, np.nan)
    hedge = np.full(n, np.nan)
    pv = np.full(n, np.nan)
    why = np.full(n, "", dtype=object)

    def window_stats(i, beta, c):
        s = B[i - lb + 1:i + 1] - beta * A[i - lb + 1:i + 1] - c
        return s[-1], s.mean(), s.std(ddof=1)

    k = -1                       # index of the fit in force
    cur, held, blocked = 0, 0, False
    tb = tc = em = es = np.nan   # trade's hedge, intercept, entry mean and std

    for j in range(n):
        i = start + j
        while k + 1 < len(fit_pos) and fit_pos[k + 1] <= i:
            k += 1
        if k >= 0:
            pv[j] = f_p[k]

        if cur == 0:
            if k < 0 or i - lb + 1 < 0:
                continue
            beta, c = f_beta[k], f_c[k]
            s, mu, sd = window_stats(i, beta, c)
            z = (s - mu) / sd if sd > 0 else np.nan
            zs[j], hedge[j] = z, beta
            if np.isnan(z):
                continue
            if blocked and abs(z) < params.entry_z:
                blocked = False
            allowed = (not gate) or f_p[k] < level
            if allowed and not blocked and abs(z) > params.entry_z:
                cur, held = (-1 if z > 0 else 1), 0
                tb, tc, em, es = beta, c, mu, sd
        else:
            held += 1
            s, mu, sd = window_stats(i, tb, tc)
            z = (s - mu) / sd if sd > 0 else np.nan
            zs[j], hedge[j] = z, tb
            z_entry = (s - em) / es if es > 0 else 0.0
            if abs(z) < params.exit_z:
                cur, why[j] = 0, "revert"
            elif -cur * z_entry > params.stop_z:
                cur, why[j], blocked = 0, "stop", True
            elif params.max_holding_days is not None and held >= params.max_holding_days:
                cur, why[j], blocked = 0, "time", True
            elif exit_on_fail and f_p[k] >= level:
                cur, why[j], blocked = 0, "broken", True

        pos[j] = cur

    idx = prices.index[start:end]
    return pd.DataFrame({
        "zscore": zs,
        "position": pos,
        "hedge_ratio": pd.Series(hedge, index=idx).ffill().bfill().to_numpy(),
        "fit_pvalue": pv,
        "exit_reason": why,
    }, index=idx)
