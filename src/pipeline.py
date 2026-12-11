"""
pipeline.py

Helpers shared by main.py, main_real_data.py and main_interactive.py, so the
three entry points run exactly the same backtest instead of three copies of it.
"""

from dataclasses import replace
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from strategy import StrategyParams, generate_signals
from backtester import BacktestParams, run_backtest
from metrics import compute_performance
from rolling import walk_forward_signals


DEFAULT_LOOKBACKS = (10, 15, 20, 30, 45, 60)
DEFAULT_ENTRY_ZS = (1.5, 2.0, 2.5)


def build_spread(prices: pd.DataFrame, hedge_ratio: float, intercept: float) -> pd.Series:
    return prices["B"] - hedge_ratio * prices["A"] - intercept


def max_holding_from_half_life(half_life: float, multiple: float = 3.0) -> Optional[int]:
    """A time stop of a few half-lives; None if the half-life isn't finite."""
    if not np.isfinite(half_life) or half_life <= 0:
        return None
    return max(1, int(round(multiple * half_life)))


def backtest_with_params(prices: pd.DataFrame, hedge_ratio: float, intercept: float,
                         strategy_params: StrategyParams, transaction_cost_bps: float = 5.0,
                         warmup_prices: Optional[pd.DataFrame] = None,
                         borrow_cost_bps_annual: float = 0.0):
    """
    Runs one backtest on `prices`. `warmup_prices` (the period just before)
    only seeds the rolling z-score window, so trading can start on day one of
    `prices`; no P&L is taken from it.

    Returns (results, report, signals).
    """
    spread = build_spread(prices, hedge_ratio, intercept)
    warmup_spread = None
    if warmup_prices is not None:
        warmup_spread = build_spread(warmup_prices, hedge_ratio, intercept)
    signals = generate_signals(spread, strategy_params, warmup_spread=warmup_spread)
    bt_params = BacktestParams(hedge_ratio=hedge_ratio, transaction_cost_bps=transaction_cost_bps,
                               borrow_cost_bps_annual=borrow_cost_bps_annual)
    results = run_backtest(prices, signals, bt_params)
    report = compute_performance(results["net_return"], results["equity"], results["position"])
    return results, report, signals


def tune_on_validation(val_prices: pd.DataFrame, hedge_ratio: float, intercept: float,
                       base_params: Optional[StrategyParams] = None,
                       warmup_prices: Optional[pd.DataFrame] = None,
                       lookbacks: Iterable[int] = DEFAULT_LOOKBACKS,
                       entry_zs: Iterable[float] = DEFAULT_ENTRY_ZS,
                       transaction_cost_bps: float = 5.0):
    """
    Grid search over lookback and entry_z on the validation period only.
    Other settings (exit_z, stop_z, max_holding_days) come from base_params.

    Returns (best_params, best_sharpe, n_tried). Keep n_tried in mind when
    reading best_sharpe: the best of 18 noisy Sharpe ratios is biased upward
    even if every configuration has zero true edge.
    """
    base_params = base_params or StrategyParams()
    best_params, best_sharpe, n_tried = None, -np.inf, 0
    for lookback in lookbacks:
        for entry_z in entry_zs:
            params = replace(base_params, lookback=lookback, entry_z=entry_z)
            _, report, _ = backtest_with_params(val_prices, hedge_ratio, intercept, params,
                                                transaction_cost_bps, warmup_prices)
            n_tried += 1
            if not np.isnan(report.sharpe) and report.sharpe > best_sharpe:
                best_sharpe, best_params = report.sharpe, params
    return best_params, best_sharpe, n_tried


def buy_and_hold(prices: pd.DataFrame, capital: float = 100_000.0):
    """50/50 buy-and-hold basket of the two legs, rebalanced daily."""
    ret = 0.5 * prices["A"].pct_change().fillna(0) + 0.5 * prices["B"].pct_change().fillna(0)
    equity = (1 + ret).cumprod() * capital
    report = compute_performance(ret, equity, pd.Series(0, index=ret.index))
    return equity, report


def backtest_walk_forward(prices: pd.DataFrame, fits: pd.DataFrame, start: int, end: int,
                          strategy_params: StrategyParams, level: float = 0.05, gate: bool = True,
                          exit_on_fail: bool = False, transaction_cost_bps: float = 5.0,
                          borrow_cost_bps_annual: float = 0.0):
    """
    Walk-forward backtest on rows [start, end) of the full `prices` history,
    using rolling fits (see rolling.py). Returns (results, report, signals).
    """
    signals = walk_forward_signals(prices, fits, start, end, strategy_params, level, gate, exit_on_fail)
    period = prices.iloc[start:end]
    bt_params = BacktestParams(hedge_ratio=float(signals["hedge_ratio"].iloc[0]),
                               transaction_cost_bps=transaction_cost_bps,
                               borrow_cost_bps_annual=borrow_cost_bps_annual)
    results = run_backtest(period, signals, bt_params)
    report = compute_performance(results["net_return"], results["equity"], results["position"])
    return results, report, signals


def tune_walk_forward(prices: pd.DataFrame, fits: pd.DataFrame, start: int, end: int,
                      base_params: Optional[StrategyParams] = None, level: float = 0.05,
                      gate: bool = True, exit_on_fail: bool = False,
                      lookbacks: Iterable[int] = DEFAULT_LOOKBACKS,
                      entry_zs: Iterable[float] = DEFAULT_ENTRY_ZS,
                      transaction_cost_bps: float = 5.0):
    """Same grid search as tune_on_validation, for the walk-forward strategy."""
    base_params = base_params or StrategyParams()
    best_params, best_sharpe, n_tried = None, -np.inf, 0
    for lookback in lookbacks:
        for entry_z in entry_zs:
            params = replace(base_params, lookback=lookback, entry_z=entry_z)
            _, report, _ = backtest_walk_forward(prices, fits, start, end, params, level, gate,
                                                 exit_on_fail, transaction_cost_bps)
            n_tried += 1
            if not np.isnan(report.sharpe) and report.sharpe > best_sharpe:
                best_sharpe, best_params = report.sharpe, params
    return best_params, best_sharpe, n_tried
