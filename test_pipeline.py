"""
test_pipeline.py

Lightweight sanity tests for the core pipeline. Run with:
    python -m pytest test_pipeline.py -v
or simply:
    python test_pipeline.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd

from data_loader import simulate_cointegrated_pair
from cointegration import test_cointegration, half_life_of_mean_reversion
from strategy import StrategyParams, generate_signals
from backtester import BacktestParams, run_backtest, train_val_test_split
from metrics import compute_performance


def test_simulated_pair_is_cointegrated():
    prices = simulate_cointegrated_pair(n_days=1000, seed=1)
    result = test_cointegration(prices)
    assert result.is_cointegrated, "Simulated pair should be cointegrated by construction"


def test_half_life_is_positive_and_finite():
    prices = simulate_cointegrated_pair(n_days=1000, seed=1)
    result = test_cointegration(prices)
    hl = half_life_of_mean_reversion(result.spread)
    assert hl > 0 and np.isfinite(hl)


def test_signals_have_no_lookahead():
    """
    The position at time t must only depend on data available up to and
    including t. We check this indirectly: the first `lookback` days
    must have position == 0, since there isn't enough history yet to
    compute a rolling z-score.
    """
    prices = simulate_cointegrated_pair(n_days=200, seed=1)
    result = test_cointegration(prices)
    params = StrategyParams(lookback=30)
    signals = generate_signals(result.spread, params)
    assert (signals["position"].iloc[:params.lookback] == 0).all()


def test_backtest_flat_position_has_zero_pnl():
    """If the position is always flat, net strategy return should be ~0 (minus costs of 0 trades)."""
    prices = simulate_cointegrated_pair(n_days=200, seed=1)
    flat_signals = pd.DataFrame({"position": np.zeros(len(prices))}, index=prices.index)
    bt_params = BacktestParams(hedge_ratio=1.5)
    results = run_backtest(prices, flat_signals, bt_params)
    assert np.allclose(results["net_return"], 0.0)


def test_train_val_test_split_sizes():
    prices = simulate_cointegrated_pair(n_days=1000, seed=1)
    train, val, test = train_val_test_split(prices, train_frac=0.5, val_frac=0.25)
    assert len(train) + len(val) + len(test) == len(prices)
    assert train.index[-1] < val.index[0] < test.index[0]  # no shuffling, chronological order preserved


def test_performance_report_runs_on_random_walk():
    """Sanity check that metrics don't blow up on a trivial random-walk return series."""
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0, 0.01, 252))
    equity = (1 + returns).cumprod() * 100_000
    positions = pd.Series(np.zeros(252))
    report = compute_performance(returns, equity, positions)
    assert np.isfinite(report.sharpe)


if __name__ == "__main__":
    tests = [
        test_simulated_pair_is_cointegrated,
        test_half_life_is_positive_and_finite,
        test_signals_have_no_lookahead,
        test_backtest_flat_position_has_zero_pnl,
        test_train_val_test_split_sizes,
        test_performance_report_runs_on_random_walk,
    ]
    for t in tests:
        t()
        print(f"PASSED: {t.__name__}")
    print("\nAll tests passed.")
