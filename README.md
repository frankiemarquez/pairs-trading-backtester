# Pairs trading backtester

A statistical arbitrage backtester for pairs trading. It tests two assets for cointegration, trades the spread between them when it drifts away from its historical mean, and evaluates the strategy on data the tuning process never got to see.

## Background

Pairs trading is a market neutral strategy. You find two assets whose prices share a long run equilibrium relationship (cointegration), then trade the spread between them. When the spread moves unusually far from its historical average, you bet on it coming back: long the cheap leg, short the expensive leg, and close the position once it reverts. Since you're long one side and short the other, the strategy doesn't care much which direction the overall market moves. It's a bet on the relationship between two specific assets, not on the market in general.

## Project structure

```
pairs_trading/
├── main.py                  # pipeline on simulated data
├── main_real_data.py        # pipeline on real market data (MSFT/INTC)
├── main_interactive.py      # pipeline on any two tickers via Yahoo Finance
├── test_pipeline.py         # unit tests
├── requirements.txt
├── src/
│   ├── data_loader.py       # simulate or load real price data
│   ├── cointegration.py     # Engle-Granger test, hedge ratio, half-life
│   ├── strategy.py          # rolling z-score signal generation
│   ├── backtester.py        # P&L simulation, train/val/test splitting
│   ├── pipeline.py          # shared tuning/backtest helpers used by all three main scripts
│   └── metrics.py           # Sharpe, Sortino, drawdown, trade-level stats
├── data/                    # real price CSVs used by main_real_data.py
├── docs/
│   ├── simulator.html       # interactive browser demo, simulated data
│   ├── real_data_viewer.html # interactive browser demo, real MSFT/INTC data
│   └── ticker_viewer.html   # loads a JSON file exported by main_interactive.py for any pair
└── outputs/                 # generated reports and plots
```

## Running it

```bash
pip install -r requirements.txt
python main.py                # simulated data
python main_real_data.py      # real data (MSFT/INTC)
python test_pipeline.py       # unit tests
```

Both scripts write a text report and a 4-panel plot to `outputs/`.

## Methodology

**Data.** `main.py` simulates two price series that are cointegrated by construction: a shared stochastic trend, plus a stationary mean reverting spread, plus some noise. That gives a known ground truth to check the pipeline logic against before pointing it at real data. `main_real_data.py` runs the same pipeline on real daily closes instead.

**Train, validation, and test split**, chronologically, roughly 50/25/25:
- Train is used only to run the cointegration test and estimate the hedge ratio (an OLS regression of one price on the other).
- Validation is used only to grid search strategy hyperparameters (rolling window length, entry and exit z-score thresholds).
- Test is touched exactly once, to report final performance. Tuning hyperparameters on the same data you report results on is one of the most common ways a backtest ends up lying to you, so this pipeline is set up so that mistake isn't really possible, rather than just relying on discipline to avoid it.

**Cointegration test.** Engle-Granger two step method: regress one price on the other to get a hedge ratio, then run an Augmented Dickey-Fuller test on the residuals (the spread). If the residuals are stationary, the pair is cointegrated. If they're not, the pipeline says so and stops instead of trading a relationship that isn't actually there. Engle-Granger is not symmetric (regressing B on A and A on B give different residuals and different p-values), so the test is run in the same direction as the hedge ratio, B on A, which is the spread that actually gets traded.

**Signals.** A rolling z-score of the spread, not a full sample one, since a full sample z-score would be using future data to generate a signal at time t. Enter when the absolute z-score passes entry_z and exit when it drops below exit_z. The rolling window of each period is seeded with the tail of the period before it, so validation and test can trade from their first day instead of sitting out the first `lookback` days.

Two risk exits sit on top of that. The stop fires when the spread has moved stop_z standard deviations further against the trade, measured with the mean and standard deviation frozen at entry. It can't use the rolling z-score, because a z-score over a window that includes the current point is capped at (n - 1) / sqrt(n): 3.61 for a 15-day window, so a stop at 4 could never fire. A time stop closes any trade still open after three half-lives. After either exit the strategy waits for |z| to come back inside entry_z before trading again, so it doesn't immediately re-enter the trade it just stopped out of.

**Backtest.** Positions are lagged by one day before being applied to returns. The hedge ratio from the price-level regression is a share ratio (hold 1 share of B against beta shares of A), so P&L is computed on exactly that spread: position × (ΔB − beta·ΔA), divided by the gross notional B + beta·A so a full position is always 1x gross exposure. Applying beta directly to percentage returns, which is the easy shortcut, quietly trades a different portfolio from the one that was tested for cointegration whenever the two prices differ. Each entry or exit costs a transaction fee in bps of the gross notional traded, and there's an optional annual borrow fee on the short leg (`borrow_cost_bps_annual`, off by default).

**Evaluation.** Sharpe, Sortino (using downside deviation over all days), Calmar, max drawdown, daily win rate, plus per-trade stats: round-trip count, trade win rate, average trade return, average holding period and time in the market. Results are compared against a 50/50 buy and hold benchmark of the same two assets over the same test window. The validation Sharpe is printed next to the number of configurations it was picked from, since the best of 18 noisy Sharpe ratios is biased upward even when none of them has any real edge.

## Choosing your own tickers

`main_interactive.py` runs the same pipeline on live data from Yahoo Finance for any two tickers, downloaded on the fly via yfinance.

```bash
python main_interactive.py
```

It prompts for two tickers and a date range. Tickers and dates can also be passed directly:

```bash
python main_interactive.py MSFT INTC
python main_interactive.py XLE XOP 2010-01-01 2023-01-01
```

It runs the full pipeline: cointegration test on the train period, hyperparameter tuning on validation, and a single evaluation on the held-out test period, then saves a report and plot named for the ticker pair. It also saves a small JSON file (`outputs/{ticker_a}_{ticker_b}_viewer_data.json`) with the test-period prices and fitted hedge ratio, which `docs/ticker_viewer.html` can load to give the same slider-based exploration as the other two viewers, for whatever pair was just downloaded. The viewer reads the JSON file locally through a file picker rather than fetching from Yahoo Finance directly in the browser, since Yahoo's data endpoints don't allow direct browser access.

## Walk-forward cointegration

A single cointegration test on the train period says nothing about whether the relationship still holds years later. `src/rolling.py` re-runs the Engle-Granger test on a trailing window (one year by default), refitting every month, using only data up to each fit's date. The walk-forward strategy then:

- opens new trades on the spread defined by the latest rolling hedge ratio, and only while the latest rolling test passes;
- keeps each open trade on the hedge ratio it was opened with, so a refit never forces a mid-trade rebalance;
- optionally closes open trades as soon as a refit says the relationship is gone.

On MSFT/INTC, 12% of one-year windows pass at 5% during train, 25% during validation, and none of the 36 during the 2015 to 2017 test period. With the gate on, the walk-forward strategy never opens a trade in the test period; with the gate off, the same strategy loses 12.8%. The rolling test would have kept you out of the breakdown. The cost is low statistical power: a one-year window fails often even when the relationship holds over a longer horizon (the full train period passes at p = 0.005), and longer windows didn't fix that here. `main_real_data.py` prints the walk-forward results and plots the rolling p-value, and the visual backtester has both strategies side by side.

## Real data results: MSFT vs INTC, 2006 to 2018

I ran the pipeline on real daily closes for 15 DJIA sector pairs. Only one, MSFT and INTC, passed the cointegration test at the 5% level (p = 0.022). A few pairs that look like obvious candidates just based on sector didn't pass at all: XOM and CVX (two oil majors, p = 0.39), JPM and GS (two banks, p = 0.92), MSFT and IBM (p = 1.0). Run `main_real_data.py` to see the full screening table.

MSFT and INTC were cointegrated in sample, from 2006 to 2011, with a hedge ratio of 0.66 and a spread half-life of around 39 days. Hyperparameters tuned on the validation period (2012 to 2014) looked promising, a 0.68 Sharpe. But on the untouched test period (2015 to 2017), the strategy actually lost money: Sharpe of -0.24, total return of -11.4%, max drawdown of -23%. A buy and hold basket of the same two stocks returned +55% over that same window.

The price chart explains why. MSFT and INTC tracked each other closely for most of the sample, then diverged sharply starting around 2015, as Microsoft's cloud business took off and Intel more or less stagnated. The historical relationship the strategy was betting on reverting just broke down in the real world, right in the period it was being traded on. A cointegration test only tells you about the past. Passing it in sample doesn't guarantee the relationship holds going forward.

A more production minded version of this would try to catch that kind of breakdown directly: periodic re-testing of cointegration, a maximum holding period, or a stop on the spread itself (the stop_z parameter here is a rough version of that last idea).

## Using your own real data

```python
from data_loader import load_csv_pair
prices = load_csv_pair("data/asset_a.csv", "data/asset_b.csv")
```

Each CSV needs `Date` and `Close` columns. Sector ETF pairs (XLE and XOP), same sector large caps (KO and PEP, GS and MS), or a stock against its own sector ETF are reasonable candidates. Real pairs aren't guaranteed to be cointegrated, which is the whole reason to run the test instead of just assuming it.

## Visual backtester (no command line)

`docs/index.html` runs the full pipeline in the browser, the same way the Python package does: the train/validation/test split, the Engle-Granger test (with MacKinnon p-values matching `statsmodels.coint`), the grid search on validation, and a single test-period run. Pick any two of the bundled tickers, or upload two CSVs with `Date` and `Close` columns, and adjust split sizes, costs, borrow fees, exit and stop levels. It shows the equity curve against buy and hold, drawdown, prices and spread across the split, the tuning heatmap, the z-score with every entry and exit, a trade log, and a robustness grid of test Sharpe for every setting. Its numbers match the Python package exactly. Open it directly, or turn on GitHub Pages for the `docs/` folder to get a link.

```bash
open docs/index.html
```

## Interactive simulator

`docs/simulator.html` is a standalone HTML page, no build step, no dependencies besides a chart library loaded from a CDN. It has sliders for lookback window, entry z-score, and transaction cost, and updates the equity curve and z-score chart live in the browser. It's a simplified, client side version meant for building intuition about how sensitive the strategy is to these parameters. It doesn't enforce the train/validation/test split the real backtest does, so its numbers are illustrative rather than results.

`docs/real_data_viewer.html` is the same kind of viewer, but built on the actual MSFT and INTC test-period prices instead of a simulation. The hedge ratio and cointegration fit come from the 2006 to 2011 train period and are held fixed; the sliders only affect signal generation and backtest parameters on the test period itself.

```bash
open docs/simulator.html
open docs/real_data_viewer.html
```

## Limitations

- Borrow costs are modeled as a flat annual rate (off by default); hard-to-borrow names and short sale constraints aren't.
- Position sizing is fixed at plus or minus one unit of spread exposure, instead of being scaled by conviction (z-score magnitude) or by volatility.
- Single pair only, no portfolio level risk management across multiple pairs.
- The pair screening table in `main_real_data.py` is precomputed on the full 2006 to 2017 sample, which includes the test period, and tests 15 pairs at the 5% level, where about 0.75 false positives are expected by chance. A cleaner version would screen on the train period only and correct for multiple testing.
- The bundled CSVs are raw closes, not adjusted for dividends. That matters for a long/short position, since the short leg pays the dividend.
