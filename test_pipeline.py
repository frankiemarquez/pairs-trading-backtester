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
from strategy import StrategyParams, generate_signals, rolling_zscore
from backtester import BacktestParams, run_backtest, train_val_test_split
from metrics import compute_performance, trade_returns
from pipeline import backtest_with_params, backtest_walk_forward
from rolling import rolling_cointegration, walk_forward_signals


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


def test_pnl_matches_share_hedged_spread():
    """
    Holding +1 spread for a day should earn (dB - beta*dA) on a gross notional
    of B + beta*A, i.e. the P&L of the exact spread we tested for cointegration.
    """
    prices = pd.DataFrame({"A": [50.0, 51.0, 49.0, 52.0], "B": [100.0, 101.0, 100.5, 99.0]})
    beta = 1.3
    signals = pd.DataFrame({"position": [1, 1, 1, 1]})
    res = run_backtest(prices, signals, BacktestParams(hedge_ratio=beta, transaction_cost_bps=0))
    a, b = prices["A"], prices["B"]
    expected = (b.diff() - beta * a.diff()) / (b.shift(1) + beta * a.shift(1))
    assert np.allclose(res["gross_return"].iloc[1:], expected.iloc[1:])
    # full position is 1x gross exposure
    assert np.allclose((res["w_A"].abs() + res["w_B"].abs()).iloc[1:], 1.0)


def test_costs_charged_once_per_side():
    prices = pd.DataFrame({"A": [10.0] * 6, "B": [20.0] * 6})
    signals = pd.DataFrame({"position": [0, 1, 1, 1, 0, 0]})
    res = run_backtest(prices, signals, BacktestParams(hedge_ratio=2.0, transaction_cost_bps=10))
    # flat prices: only costs, one entry + one exit, each 10 bps of 1x gross
    assert np.isclose(res["net_return"].sum(), -0.002)


def test_rolling_zscore_is_bounded():
    """Why stop_z uses entry-frozen stats: rolling |z| can't exceed (n-1)/sqrt(n)."""
    rng = np.random.default_rng(0)
    spread = pd.Series(np.cumsum(rng.normal(size=2000)))
    for n in (10, 15, 20):
        z = rolling_zscore(spread, n)["zscore"].abs().max()
        assert z <= (n - 1) / np.sqrt(n) + 1e-9


def test_stop_fires_and_does_not_reenter():
    # Spread sits near 0, drops (entry long), then keeps collapsing (stop).
    rng = np.random.default_rng(3)
    calm = rng.normal(0, 1, 40)
    blowout = -3 - np.arange(30) * 1.5
    spread = pd.Series(np.concatenate([calm, blowout]))
    params = StrategyParams(lookback=20, entry_z=2.0, exit_z=0.5, stop_z=4.0)
    sig = generate_signals(spread, params)
    assert (sig["exit_reason"] == "stop").sum() == 1
    stop_i = int(np.flatnonzero(sig["exit_reason"] == "stop")[0])
    # still far from the mean after the stop, so it must stay flat
    assert (sig["position"].iloc[stop_i:] == 0).all()


def test_time_stop():
    spread = pd.Series(np.concatenate([np.zeros(10) + np.tile([0.1, -0.1], 5), np.full(30, -5.0) - np.linspace(0, 0.5, 30)]))
    params = StrategyParams(lookback=10, entry_z=1.5, exit_z=0.1, stop_z=1e9, max_holding_days=5)
    sig = generate_signals(spread, params)
    assert (sig["exit_reason"] == "time").sum() >= 1
    held = (sig["position"] != 0).astype(int)
    longest_run = held.groupby((held != held.shift()).cumsum()).sum().max()
    assert longest_run <= 5


def test_warmup_lets_trading_start_immediately():
    prices = simulate_cointegrated_pair(n_days=400, seed=1)
    spread = prices["B"] - 1.5 * prices["A"]
    z = rolling_zscore(spread.iloc[200:], 30, warmup_spread=spread.iloc[:200])["zscore"]
    assert z.notna().all()
    # and it equals the z-score computed on the joined series (no lookahead)
    full = rolling_zscore(spread, 30)["zscore"].iloc[200:]
    assert np.allclose(z, full)


def test_trade_returns_counts_round_trips():
    positions = pd.Series([0, 1, 1, 0, 0, -1, -1, -1, 0])
    returns = pd.Series([0, -0.001, 0.01, 0.02, 0, -0.001, -0.01, 0.0, 0.005])
    trades = trade_returns(returns, positions)
    assert len(trades) == 2
    assert np.isclose(trades["trade_return"].iloc[0], (0.999 * 1.01 * 1.02) - 1)
    assert list(trades["holding_days"]) == [2, 3]


def test_sortino_uses_downside_deviation():
    returns = pd.Series([0.01, -0.01, 0.01, -0.01] * 63)
    equity = (1 + returns).cumprod()
    rep = compute_performance(returns, equity, pd.Series(0, index=returns.index))
    dd = np.sqrt((returns.clip(upper=0) ** 2).mean())
    assert np.isclose(rep.sortino, returns.mean() / dd * np.sqrt(252))


def test_simulated_pair_profitable_before_costs():
    """On a pair cointegrated by construction, gross P&L should be clearly positive."""
    prices = simulate_cointegrated_pair(n_days=1500, seed=42)
    _, _, test = train_val_test_split(prices)
    _, report, _ = backtest_with_params(test, 1.5, 0.0, StrategyParams(lookback=20, entry_z=2.0),
                                        transaction_cost_bps=0)
    assert report.sharpe > 1.0


def test_rolling_fits_use_only_past_data():
    """Changing prices after a fit's date must not change that fit."""
    prices = simulate_cointegrated_pair(n_days=600, seed=2)
    fits = rolling_cointegration(prices, window=200, step=50)
    cutoff = fits.index[2]
    shocked = prices.copy()
    shocked.loc[shocked.index > cutoff, "B"] *= 1.5
    fits2 = rolling_cointegration(shocked, window=200, step=50)
    assert np.allclose(fits.loc[:cutoff].to_numpy(), fits2.loc[:cutoff].to_numpy())


def test_walk_forward_trade_keeps_its_hedge_ratio():
    prices = simulate_cointegrated_pair(n_days=900, seed=4)
    fits = rolling_cointegration(prices, window=200, step=20)
    sig = walk_forward_signals(prices, fits, 400, 900, StrategyParams(lookback=20, entry_z=1.5), gate=False)
    pos, hedge = sig["position"].to_numpy(), sig["hedge_ratio"].to_numpy()
    for t in range(1, len(pos)):
        if pos[t] != 0 and pos[t - 1] == pos[t]:
            assert hedge[t] == hedge[t - 1]   # no refit mid-trade


def test_walk_forward_gate_blocks_entries():
    prices = simulate_cointegrated_pair(n_days=900, seed=4)
    fits = rolling_cointegration(prices, window=200, step=20)
    failing = fits.assign(pvalue=0.9)       # pretend every rolling test fails
    sig = walk_forward_signals(prices, failing, 400, 900, StrategyParams(lookback=20, entry_z=1.5), gate=True)
    assert (sig["position"] == 0).all()
    _, report, _ = backtest_walk_forward(prices, failing, 400, 900, StrategyParams(lookback=20, entry_z=1.5))
    assert report.num_trades == 0


if __name__ == "__main__":
    tests = [
        test_simulated_pair_is_cointegrated,
        test_half_life_is_positive_and_finite,
        test_signals_have_no_lookahead,
        test_backtest_flat_position_has_zero_pnl,
        test_train_val_test_split_sizes,
        test_performance_report_runs_on_random_walk,
        test_pnl_matches_share_hedged_spread,
        test_costs_charged_once_per_side,
        test_rolling_zscore_is_bounded,
        test_stop_fires_and_does_not_reenter,
        test_time_stop,
        test_warmup_lets_trading_start_immediately,
        test_trade_returns_counts_round_trips,
        test_sortino_uses_downside_deviation,
        test_simulated_pair_profitable_before_costs,
        test_rolling_fits_use_only_past_data,
        test_walk_forward_trade_keeps_its_hedge_ratio,
        test_walk_forward_gate_blocks_entries,
    ]
    for t in tests:
        t()
        print(f"PASSED: {t.__name__}")
    print("\nAll tests passed.")
