"""
cointegration.py

Statistical tests to decide WHETHER a pair is a legitimate pairs-trading
candidate before ever backtesting it. This is the step that separates a
real quant workflow from a curve-fit backtest: you form your hypothesis
(these two assets share a long-run equilibrium) and test it on data BEFORE
looking at strategy P&L.

Method: Engle-Granger two-step cointegration test.
  1. Regress B on A (OLS) to estimate the hedge ratio (beta).
  2. Test the regression residuals (the "spread") for stationarity using
     an Augmented Dickey-Fuller test. If the residuals are stationary,
     A and B are cointegrated.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


@dataclass
class CointegrationResult:
    hedge_ratio: float
    intercept: float
    adf_pvalue: float
    engle_granger_pvalue: float
    is_cointegrated: bool
    spread: pd.Series


def test_cointegration(prices: pd.DataFrame, significance: float = 0.05) -> CointegrationResult:
    """
    Runs the Engle-Granger test on a two-column price DataFrame ['A', 'B'].

    Returns a CointegrationResult with the estimated hedge ratio, both the
    ADF p-value (on OLS residuals) and the statsmodels `coint` p-value
    (which uses proper cointegration critical values, not plain ADF ones),
    and the resulting spread series.
    """
    a = prices["A"]
    b = prices["B"]

    # Step 1: estimate hedge ratio via OLS: B = beta * A + alpha + residual
    x = sm.add_constant(a)
    model = sm.OLS(b, x).fit()
    intercept, hedge_ratio = model.params["const"], model.params["A"]
    spread = b - hedge_ratio * a - intercept

    # Step 2: test residual stationarity
    adf_stat, adf_pvalue, *_ = adfuller(spread, autolag="AIC")

    # Cross-check with statsmodels' dedicated cointegration test. coint(y0, y1)
    # regresses y0 on y1, so B goes first to test the same regression (B on A)
    # the hedge ratio above came from. Engle-Granger is not symmetric: coint(a, b)
    # tests A-on-B, a different spread from the one we trade.
    _, eg_pvalue, _ = coint(b, a)

    is_cointegrated = bool(eg_pvalue < significance)

    return CointegrationResult(
        hedge_ratio=hedge_ratio,
        intercept=intercept,
        adf_pvalue=adf_pvalue,
        engle_granger_pvalue=eg_pvalue,
        is_cointegrated=is_cointegrated,
        spread=spread,
    )


def half_life_of_mean_reversion(spread: pd.Series) -> float:
    """
    Estimates the half-life of mean reversion for the spread using the
    Ornstein-Uhlenbeck analogy: regress the change in spread on the
    lagged spread level. A shorter half-life means the spread reverts
    faster, which generally makes for a more tradeable (and lower-risk)
    signal.

        d(spread_t) = lambda * spread_(t-1) + eps_t
        half_life = -ln(2) / lambda
    """
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()
    spread_lag = spread_lag.loc[spread_diff.index]

    x = sm.add_constant(spread_lag)
    model = sm.OLS(spread_diff, x).fit()
    lam = model.params.iloc[1]

    if lam >= 0:
        return np.inf  # not mean-reverting
    return -np.log(2) / lam
