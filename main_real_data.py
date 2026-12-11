"""
main_real_data.py

Same pipeline as main.py, but run on REAL market data instead of the
simulation: MSFT vs INTC daily closes, 2006-2018 (source: DJIA historical
price dataset, see data/ folder).

This file also documents an important, deliberately-included negative
result: XOM vs CVX -- two oil majors that LOOK like a textbook pairs-trade
candidate -- fail the cointegration test over this same window (Engle-
Granger p = 0.39). That's not a bug. Real cointegrating relationships are
rare and can break down; a systematic pairs-trading process has to
actually run the test and be willing to reject "obvious" pairs, not just
trade whatever a screener's intuition likes. See the printed screening
table below for the full comparison across 15 DJIA sector pairs.

Run with:
    python main_real_data.py
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_csv_pair
from cointegration import test_cointegration, half_life_of_mean_reversion
from strategy import StrategyParams
from backtester import train_val_test_split
from metrics import compute_drawdown_series
from pipeline import (backtest_with_params, backtest_walk_forward, buy_and_hold,
                      max_holding_from_half_life, tune_on_validation, tune_walk_forward)
from rolling import rolling_cointegration

ROLLING_WINDOW = 252   # trailing days per rolling Engle-Granger test (about one year)
ROLLING_STEP = 21      # refit about once a month


SCREENING_RESULTS = [
    ("MSFT", "INTC", 0.0221, True),
    ("KO", "PG", 0.1123, False),
    ("CSCO", "INTC", 0.1213, False),
    ("PFE", "MRK", 0.1290, False),
    ("UNH", "JNJ", 0.3348, False),
    ("XOM", "CVX", 0.3870, False),
    ("MSFT", "CSCO", 0.4206, False),
    ("KO", "MRK", 0.5117, False),
    ("AXP", "TRV", 0.5340, False),
    ("JNJ", "PFE", 0.7259, False),
    ("HD", "WMT", 0.7502, False),
    ("MMM", "CAT", 0.8504, False),
    ("JNJ", "MRK", 0.8581, False),
    ("JPM", "GS", 0.9214, False),
    ("MSFT", "IBM", 1.0000, False),
]


def main():
    os.makedirs("outputs", exist_ok=True)

    print("=== Pair Screening (precomputed, full sample, 15 DJIA sector pairs) ===")
    print(f"{'Pair':<15}{'EG p-value':<12}{'Cointegrated?'}")
    for a, b, pval, is_coint in SCREENING_RESULTS:
        print(f"{a+'/'+b:<15}{pval:<12}{is_coint}")
    print(
        "\nOnly MSFT/INTC passes at the 5% level. Note XOM/CVX -- a pair "
        "that looks like a natural candidate on sector logic alone -- does "
        "NOT pass. This is why you test rather than assume.\n"
    )
    n_pairs = len(SCREENING_RESULTS)
    print(
        f"Two caveats on this table. (1) The p-values are precomputed on the "
        f"full 2006-2017 sample, which includes the test period, so the pair "
        f"was selected using data the backtest later trades on. A clean "
        f"version screens on the train period only. (2) Testing {n_pairs} pairs "
        f"at 5% gives about {0.05 * n_pairs:.2f} false positives by chance, so "
        f"one pass is what you'd expect even with zero real cointegration. "
        f"A Bonferroni threshold would be {0.05 / n_pairs:.4f}, which MSFT/INTC "
        f"(p = 0.022) does not clear.\n"
    )

    # ---- 1. Load REAL data --------------------------------------------------
    prices = load_csv_pair("data/msft.csv", "data/intc.csv")
    print(f"Loaded {len(prices)} trading days: {prices.index[0].date()} -> {prices.index[-1].date()}\n")

    # ---- 2. Three-way split --------------------------------------------------
    train, val, test = train_val_test_split(prices, train_frac=0.5, val_frac=0.25)
    print(f"Train period: {train.index[0].date()} -> {train.index[-1].date()} ({len(train)} days)")
    print(f"Val period:   {val.index[0].date()} -> {val.index[-1].date()} ({len(val)} days)")
    print(f"Test period:  {test.index[0].date()} -> {test.index[-1].date()} ({len(test)} days)\n")

    # ---- 3. Cointegration on TRAIN only --------------------------------------
    coint_result = test_cointegration(train)
    half_life = half_life_of_mean_reversion(coint_result.spread)

    print("=== Cointegration Test (in-sample / train, MSFT vs INTC) ===")
    print(f"Hedge ratio (beta):         {coint_result.hedge_ratio:.4f}")
    print(f"Engle-Granger p-value:      {coint_result.engle_granger_pvalue:.4f}")
    print(f"ADF p-value on residuals:   {coint_result.adf_pvalue:.4f}")
    print(f"Cointegrated at 5%?        {coint_result.is_cointegrated}")
    print(f"Spread half-life (days):   {half_life:.1f}\n")

    if not coint_result.is_cointegrated:
        print("WARNING: not cointegrated on this train split. Stopping here "
              "would be the right call in a real workflow.\n")
        return

    # ---- 4. Tune on VALIDATION only -------------------------------------------
    base_params = StrategyParams(exit_z=0.5, stop_z=4.0,
                                 max_holding_days=max_holding_from_half_life(half_life))
    best_params, val_sharpe, n_tried = tune_on_validation(
        val, coint_result.hedge_ratio, coint_result.intercept, base_params, warmup_prices=train)
    print("=== Hyperparameter Tuning (validation set only) ===")
    print(f"Best lookback / entry_z:   {best_params.lookback} / {best_params.entry_z}")
    print(f"Validation Sharpe:         {val_sharpe:.2f} (best of {n_tried} configurations, so biased upward)\n")

    # ---- 5. Evaluate ONCE on test ---------------------------------------------
    results, report, signals = backtest_with_params(
        test, coint_result.hedge_ratio, coint_result.intercept, best_params, warmup_prices=val)

    print("=== Final Out-of-Sample Performance (test set, touched once) ===")
    print(report)

    bh_equity, bh_report = buy_and_hold(test)
    print("=== Benchmark: Buy & Hold 50/50 Basket (MSFT + INTC) ===")
    print(bh_report)

    # ---- 6. Walk-forward: re-test cointegration on a rolling window ----------
    # Each fit uses only data up to its own date, so this is still out of sample.
    # New trades open only while the latest rolling test passes.
    fits = rolling_cointegration(prices, ROLLING_WINDOW, ROLLING_STEP)
    i_val, i_test = len(train), len(train) + len(val)
    wf_params, wf_val_sharpe, _ = tune_walk_forward(prices, fits, i_val, i_test, base_params, level=0.05, gate=True)
    wf_results, wf_report, wf_signals = backtest_walk_forward(prices, fits, i_test, len(prices), wf_params,
                                                              level=0.05, gate=True)
    test_fits = fits[fits.index >= test.index[0]]
    print(f"=== Walk-forward (rolling {ROLLING_WINDOW}-day test, refit every {ROLLING_STEP} days) ===")
    print(f"Rolling tests passing at 5% during test: {(test_fits.pvalue < 0.05).mean():.0%} of {len(test_fits)}")
    print(f"Tuned lookback / entry_z:  {wf_params.lookback} / {wf_params.entry_z} (validation Sharpe {wf_val_sharpe:.2f})")
    print(wf_report)

    report_text = (
        "PAIRS TRADING STRATEGY - REAL DATA BACKTEST REPORT\n"
        "===================================================\n\n"
        "Pair: MSFT vs INTC (only pair to pass screening out of 15 DJIA sector pairs)\n\n"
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
        f"  Validation Sharpe:      {val_sharpe:.2f} (best of {n_tried})\n"
        f"  Max holding days:       {best_params.max_holding_days}\n\n"
        "Strategy performance (test set, evaluated once):\n"
        f"{report}\n"
        "Buy & Hold benchmark (test set):\n"
        f"{bh_report}\n"
        f"Walk-forward, rolling {ROLLING_WINDOW}-day cointegration test refit every {ROLLING_STEP} days,\n"
        f"trading only while the latest test passes at 5% "
        f"({(test_fits.pvalue < 0.05).mean():.0%} of test-period fits passed):\n"
        f"{wf_report}\n"
    )
    with open("outputs/backtest_report_real_data.txt", "w") as f:
        f.write(report_text)

    # ---- 6. Plots --------------------------------------------------------------
    fig, axes = plt.subplots(5, 1, figsize=(11, 17), sharex=False)

    axes[0].plot(train.index, train["A"], label="MSFT (train)", color="tab:blue")
    axes[0].plot(train.index, train["B"], label="INTC (train)", color="tab:orange")
    axes[0].plot(val.index, val["A"], color="tab:blue", alpha=0.6, linestyle="-.")
    axes[0].plot(val.index, val["B"], color="tab:orange", alpha=0.6, linestyle="-.")
    axes[0].plot(test.index, test["A"], color="tab:blue", alpha=0.5, linestyle="--")
    axes[0].plot(test.index, test["B"], color="tab:orange", alpha=0.5, linestyle="--")
    axes[0].axvline(val.index[0], color="gray", linestyle=":", linewidth=1)
    axes[0].axvline(test.index[0], color="black", linestyle=":", linewidth=1, label="test split")
    axes[0].set_title("MSFT vs INTC prices (solid=train, dash-dot=val, dashed=test)")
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

    axes[4].plot(fits.index, fits["pvalue"], color="black", linewidth=1.2)
    axes[4].axhline(0.05, color="red", linestyle="--", linewidth=1, label="5% level")
    axes[4].axvline(val.index[0], color="gray", linestyle=":", linewidth=1)
    axes[4].axvline(test.index[0], color="black", linestyle=":", linewidth=1)
    axes[4].set_yscale("log")
    axes[4].set_title(f"Rolling {ROLLING_WINDOW}-day Engle-Granger p-value (below the line = cointegrated)")
    axes[4].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("outputs/backtest_plots_real_data.png", dpi=150)
    print("\nSaved report to outputs/backtest_report_real_data.txt")
    print("Saved plots to outputs/backtest_plots_real_data.png")


if __name__ == "__main__":
    main()
