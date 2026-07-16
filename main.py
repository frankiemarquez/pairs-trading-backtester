"""
main.py

End-to-end pipeline:
  1. Load data (simulated cointegrated pair by default).
  2. Split into in-sample (train) / out-of-sample (test) periods.
  3. Test cointegration and estimate hedge ratio on TRAIN only.
  4. Generate signals and backtest on the TEST period only, using the
     hedge ratio estimated from train (i.e. no information from the test
     period leaks into how the strategy is specified).
  5. Report performance metrics and save plots.

Run with:
    python main.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import simulate_cointegrated_pair
from cointegration import test_cointegration, half_life_of_mean_reversion
from strategy import StrategyParams, generate_signals
from backtester import BacktestParams, run_backtest, train_val_test_split
from metrics import compute_performance, compute_drawdown_series


def build_spread(prices: pd.DataFrame, hedge_ratio: float, intercept: float) -> pd.Series:
    return prices["B"] - hedge_ratio * prices["A"] - intercept


def backtest_with_params(prices: pd.DataFrame, hedge_ratio: float, intercept: float,
                          strategy_params: StrategyParams, transaction_cost_bps: float = 5.0):
    spread = build_spread(prices, hedge_ratio, intercept)
    signals = generate_signals(spread, strategy_params)
    bt_params = BacktestParams(hedge_ratio=hedge_ratio, transaction_cost_bps=transaction_cost_bps)
    results = run_backtest(prices, signals, bt_params)
    report = compute_performance(results["net_return"], results["equity"], results["position"])
    return results, report


def tune_on_validation(val_prices: pd.DataFrame, hedge_ratio: float, intercept: float):
    """
    Grid search over strategy hyperparameters using ONLY the validation
    set. The test set is never touched during this search, so whatever
    performance we later report on test is an honest estimate rather than
    a curve-fit one.
    """
    best_params, best_sharpe = None, -np.inf
    for lookback in (10, 15, 20, 30, 45, 60):
        for entry_z in (1.5, 2.0, 2.5):
            params = StrategyParams(lookback=lookback, entry_z=entry_z, exit_z=0.5, stop_z=4.0)
            _, report = backtest_with_params(val_prices, hedge_ratio, intercept, params)
            if not np.isnan(report.sharpe) and report.sharpe > best_sharpe:
                best_sharpe, best_params = report.sharpe, params
    return best_params, best_sharpe


def main():
    os.makedirs("outputs", exist_ok=True)

    # ---- 1. Load data -----------------------------------------------------
    prices = simulate_cointegrated_pair(n_days=1500, seed=42)

    # ---- 2. Three-way split: train / validation / test --------------------
    train, val, test = train_val_test_split(prices, train_frac=0.5, val_frac=0.25)
    print(f"Train period: {train.index[0].date()} -> {train.index[-1].date()} ({len(train)} days)")
    print(f"Val period:   {val.index[0].date()} -> {val.index[-1].date()} ({len(val)} days)")
    print(f"Test period:  {test.index[0].date()} -> {test.index[-1].date()} ({len(test)} days)\n")

    # ---- 3. Cointegration test + hedge ratio, fit on TRAIN only -----------
    coint_result = test_cointegration(train)
    half_life = half_life_of_mean_reversion(coint_result.spread)

    print("=== Cointegration Test (in-sample / train) ===")
    print(f"Hedge ratio (beta):         {coint_result.hedge_ratio:.4f}")
    print(f"Engle-Granger p-value:      {coint_result.engle_granger_pvalue:.4f}")
    print(f"ADF p-value on residuals:   {coint_result.adf_pvalue:.4f}")
    print(f"Cointegrated at 5%?        {coint_result.is_cointegrated}")
    print(f"Spread half-life (days):   {half_life:.1f}\n")

    if not coint_result.is_cointegrated:
        print("WARNING: pair is not cointegrated in-sample. In a real project "
              "you would stop here and search for a different pair rather than "
              "trade a spurious relationship.\n")

    # ---- 4. Tune strategy hyperparameters on VALIDATION only ---------------
    best_params, val_sharpe = tune_on_validation(val, coint_result.hedge_ratio, coint_result.intercept)
    print("=== Hyperparameter Tuning (validation set only) ===")
    print(f"Best lookback / entry_z:   {best_params.lookback} / {best_params.entry_z}")
    print(f"Validation Sharpe:         {val_sharpe:.2f}\n")

    # ---- 5. Evaluate ONCE on the untouched TEST set ------------------------
    results, report = backtest_with_params(test, coint_result.hedge_ratio, coint_result.intercept, best_params)
    signals = generate_signals(build_spread(test, coint_result.hedge_ratio, coint_result.intercept), best_params)

    print("=== Final Out-of-Sample Performance (test set, touched once) ===")
    print(report)

    # Benchmark: buy-and-hold a 50/50 basket of A and B over the same test period
    bh_return = 0.5 * test["A"].pct_change().fillna(0) + 0.5 * test["B"].pct_change().fillna(0)
    bh_equity = (1 + bh_return).cumprod() * 100_000.0
    bh_report = compute_performance(bh_return, bh_equity, pd.Series(0, index=bh_return.index))
    print("=== Benchmark: Buy & Hold 50/50 Basket ===")
    print(bh_report)

    report_text = (
        "PAIRS TRADING STRATEGY - BACKTEST REPORT\n"
        "=========================================\n\n"
        f"Train period: {train.index[0].date()} -> {train.index[-1].date()}\n"
        f"Val period:   {val.index[0].date()} -> {val.index[-1].date()}\n"
        f"Test period:  {test.index[0].date()} -> {test.index[-1].date()}\n\n"
        "Cointegration (fit on train only):\n"
        f"  Hedge ratio:            {coint_result.hedge_ratio:.4f}\n"
        f"  Engle-Granger p-value:  {coint_result.engle_granger_pvalue:.4f}\n"
        f"  Spread half-life:       {half_life:.1f} days\n\n"
        "Hyperparameter tuning (validation set only):\n"
        f"  Best lookback:          {best_params.lookback}\n"
        f"  Best entry_z:           {best_params.entry_z}\n"
        f"  Validation Sharpe:      {val_sharpe:.2f}\n\n"
        "Strategy performance (test set, evaluated once):\n"
        f"{report}\n"
        "Buy & Hold benchmark (test set):\n"
        f"{bh_report}\n"
    )
    with open("outputs/backtest_report.txt", "w") as f:
        f.write(report_text)

    # ---- 6. Plots -----------------------------------------------------------
    fig, axes = plt.subplots(4, 1, figsize=(11, 14), sharex=False)

    axes[0].plot(train.index, train["A"], label="A (train)", color="tab:blue")
    axes[0].plot(train.index, train["B"], label="B (train)", color="tab:orange")
    axes[0].plot(val.index, val["A"], label="A (val)", color="tab:blue", alpha=0.6, linestyle="-.")
    axes[0].plot(val.index, val["B"], label="B (val)", color="tab:orange", alpha=0.6, linestyle="-.")
    axes[0].plot(test.index, test["A"], label="A (test)", color="tab:blue", alpha=0.5, linestyle="--")
    axes[0].plot(test.index, test["B"], label="B (test)", color="tab:orange", alpha=0.5, linestyle="--")
    axes[0].axvline(val.index[0], color="gray", linestyle=":", linewidth=1)
    axes[0].axvline(test.index[0], color="black", linestyle=":", linewidth=1, label="test split")
    axes[0].set_title("Asset Prices (solid=train, dash-dot=val, dashed=test)")
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].plot(signals.index, signals["zscore"], color="purple")
    axes[1].axhline(best_params.entry_z, color="red", linestyle="--", linewidth=1)
    axes[1].axhline(-best_params.entry_z, color="red", linestyle="--", linewidth=1)
    axes[1].axhline(best_params.exit_z, color="green", linestyle=":", linewidth=1)
    axes[1].axhline(-best_params.exit_z, color="green", linestyle=":", linewidth=1)
    axes[1].set_title("Spread Z-Score (Test Set) with Entry/Exit Bands")

    axes[2].plot(results.index, results["equity"], label="Pairs Strategy", color="tab:green")
    axes[2].plot(bh_equity.index, bh_equity, label="Buy & Hold Benchmark", color="tab:gray", alpha=0.7)
    axes[2].set_title("Equity Curve (Test Set)")
    axes[2].legend(fontsize=8)

    dd = compute_drawdown_series(results["equity"])
    axes[3].fill_between(dd.index, dd, 0, color="tab:red", alpha=0.4)
    axes[3].set_title("Drawdown (Test Set)")

    plt.tight_layout()
    plt.savefig("outputs/backtest_plots.png", dpi=150)
    print("\nSaved report to outputs/backtest_report.txt")
    print("Saved plots to outputs/backtest_plots.png")


if __name__ == "__main__":
    main()
