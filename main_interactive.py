"""
main_interactive.py

Same pipeline as main_real_data.py, but instead of a fixed pair, it lets
you type in any two tickers and a date range, downloads the data live
from Yahoo Finance via yfinance, and runs the full cointegration test,
train/validation/test split, hyperparameter tuning, and backtest on
whatever you enter.

Requires an internet connection and the yfinance package
(pip install yfinance).

Run with:
    python main_interactive.py

Or pass tickers directly as arguments:
    python main_interactive.py MSFT INTC
    python main_interactive.py MSFT INTC 2010-01-01 2020-01-01
"""

import sys
import os
import json

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_yahoo_pair
from cointegration import test_cointegration, half_life_of_mean_reversion
from strategy import StrategyParams, generate_signals
from backtester import BacktestParams, run_backtest, train_val_test_split
from metrics import compute_performance, compute_drawdown_series


def build_spread(prices, hedge_ratio, intercept):
    return prices["B"] - hedge_ratio * prices["A"] - intercept


def backtest_with_params(prices, hedge_ratio, intercept, strategy_params, transaction_cost_bps=5.0):
    spread = build_spread(prices, hedge_ratio, intercept)
    signals = generate_signals(spread, strategy_params)
    bt_params = BacktestParams(hedge_ratio=hedge_ratio, transaction_cost_bps=transaction_cost_bps)
    results = run_backtest(prices, signals, bt_params)
    report = compute_performance(results["net_return"], results["equity"], results["position"])
    return results, report


def tune_on_validation(val_prices, hedge_ratio, intercept):
    best_params, best_sharpe = None, -np.inf
    for lookback in (10, 15, 20, 30, 45, 60):
        for entry_z in (1.5, 2.0, 2.5):
            params = StrategyParams(lookback=lookback, entry_z=entry_z, exit_z=0.5, stop_z=4.0)
            _, report = backtest_with_params(val_prices, hedge_ratio, intercept, params)
            if not np.isnan(report.sharpe) and report.sharpe > best_sharpe:
                best_sharpe, best_params = report.sharpe, params
    return best_params, best_sharpe


def get_inputs():
    if len(sys.argv) >= 3:
        ticker_a, ticker_b = sys.argv[1].upper(), sys.argv[2].upper()
        start = sys.argv[3] if len(sys.argv) > 3 else "2015-01-01"
        end = sys.argv[4] if len(sys.argv) > 4 else None
        if end and end.strip().lower() == "today":
            end = None
        return ticker_a, ticker_b, start, end

    ticker_a = input("First ticker (e.g. MSFT): ").strip().upper()
    ticker_b = input("Second ticker (e.g. INTC): ").strip().upper()
    start = input("Start date, e.g. 2015-01-01 (leave blank for 2015-01-01): ").strip() or "2015-01-01"
    end = input("End date, e.g. 2024-01-01 (leave blank for today): ").strip() or None
    if end and end.strip().lower() == "today":
        end = None
    return ticker_a, ticker_b, start, end


def main():
    os.makedirs("outputs", exist_ok=True)

    ticker_a, ticker_b, start, end = get_inputs()
    print(f"\nDownloading {ticker_a} and {ticker_b} from {start} to {end or 'today'}...")

    try:
        prices = load_yahoo_pair(ticker_a, ticker_b, start=start, end=end)
    except Exception as e:
        print(f"Download failed: {e}")
        print("Check that both tickers are valid and yfinance is installed (pip install yfinance).")
        return

    if len(prices) < 100:
        print(f"Only {len(prices)} overlapping trading days found, too few to split into train/val/test.")
        return

    print(f"Loaded {len(prices)} trading days: {prices.index[0].date()} -> {prices.index[-1].date()}\n")

    train, val, test = train_val_test_split(prices, train_frac=0.5, val_frac=0.25)
    print(f"Train period: {train.index[0].date()} -> {train.index[-1].date()} ({len(train)} days)")
    print(f"Val period:   {val.index[0].date()} -> {val.index[-1].date()} ({len(val)} days)")
    print(f"Test period:  {test.index[0].date()} -> {test.index[-1].date()} ({len(test)} days)\n")

    coint_result = test_cointegration(train)
    half_life = half_life_of_mean_reversion(coint_result.spread)

    print(f"=== Cointegration Test (in-sample / train, {ticker_a} vs {ticker_b}) ===")
    print(f"Hedge ratio (beta):         {coint_result.hedge_ratio:.4f}")
    print(f"Engle-Granger p-value:      {coint_result.engle_granger_pvalue:.4f}")
    print(f"ADF p-value on residuals:   {coint_result.adf_pvalue:.4f}")
    print(f"Cointegrated at 5%?        {coint_result.is_cointegrated}")
    print(f"Spread half-life (days):   {half_life:.1f}\n")

    if not coint_result.is_cointegrated:
        print(f"{ticker_a} and {ticker_b} are not cointegrated over this window at the 5% level.")
        print("The pipeline stops here rather than trading a relationship that isn't there.\n")
        return

    best_params, val_sharpe = tune_on_validation(val, coint_result.hedge_ratio, coint_result.intercept)
    print("=== Hyperparameter Tuning (validation set only) ===")
    print(f"Best lookback / entry_z:   {best_params.lookback} / {best_params.entry_z}")
    print(f"Validation Sharpe:         {val_sharpe:.2f}\n")

    results, report = backtest_with_params(test, coint_result.hedge_ratio, coint_result.intercept, best_params)
    signals = generate_signals(build_spread(test, coint_result.hedge_ratio, coint_result.intercept), best_params)

    print("=== Final Out-of-Sample Performance (test set, touched once) ===")
    print(report)

    bh_return = 0.5 * test["A"].pct_change().fillna(0) + 0.5 * test["B"].pct_change().fillna(0)
    bh_equity = (1 + bh_return).cumprod() * 100_000.0
    bh_report = compute_performance(bh_return, bh_equity, pd.Series(0, index=bh_return.index))
    print(f"=== Benchmark: Buy & Hold 50/50 Basket ({ticker_a} + {ticker_b}) ===")
    print(bh_report)

    slug = f"{ticker_a.lower()}_{ticker_b.lower()}"
    report_text = (
        f"PAIRS TRADING STRATEGY - {ticker_a} vs {ticker_b}\n"
        f"{'=' * (24 + len(ticker_a) + len(ticker_b))}\n\n"
        f"Data range: {prices.index[0].date()} -> {prices.index[-1].date()}\n"
        f"Train: {train.index[0].date()} -> {train.index[-1].date()}\n"
        f"Val:   {val.index[0].date()} -> {val.index[-1].date()}\n"
        f"Test:  {test.index[0].date()} -> {test.index[-1].date()}\n\n"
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
    with open(f"outputs/backtest_report_{slug}.txt", "w") as f:
        f.write(report_text)

    fig, axes = plt.subplots(4, 1, figsize=(11, 14), sharex=False)

    axes[0].plot(train.index, train["A"], label=f"{ticker_a} (train)", color="tab:blue")
    axes[0].plot(train.index, train["B"], label=f"{ticker_b} (train)", color="tab:orange")
    axes[0].plot(val.index, val["A"], color="tab:blue", alpha=0.6, linestyle="-.")
    axes[0].plot(val.index, val["B"], color="tab:orange", alpha=0.6, linestyle="-.")
    axes[0].plot(test.index, test["A"], color="tab:blue", alpha=0.5, linestyle="--")
    axes[0].plot(test.index, test["B"], color="tab:orange", alpha=0.5, linestyle="--")
    axes[0].axvline(val.index[0], color="gray", linestyle=":", linewidth=1)
    axes[0].axvline(test.index[0], color="black", linestyle=":", linewidth=1, label="test split")
    axes[0].set_title(f"{ticker_a} vs {ticker_b} prices (solid=train, dash-dot=val, dashed=test)")
    axes[0].legend(fontsize=8)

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
    plot_path = f"outputs/backtest_plots_{slug}.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\nSaved report to outputs/backtest_report_{slug}.txt")
    print(f"Saved plots to {plot_path}")

    viewer_data = {
        "ticker_a": ticker_a,
        "ticker_b": ticker_b,
        "dates": [d.strftime("%Y-%m-%d") for d in test.index],
        "a": [round(x, 4) for x in test["A"].tolist()],
        "b": [round(x, 4) for x in test["B"].tolist()],
        "hedge_ratio": round(coint_result.hedge_ratio, 6),
        "intercept": round(coint_result.intercept, 6),
        "default_lookback": best_params.lookback,
        "default_entry_z": best_params.entry_z,
    }
    viewer_path = f"outputs/{slug}_viewer_data.json"
    with open(viewer_path, "w") as f:
        json.dump(viewer_data, f)
    print(f"Saved viewer data to {viewer_path}")
    print(f"Open docs/ticker_viewer.html and load this file to explore it visually.")


if __name__ == "__main__":
    main()
