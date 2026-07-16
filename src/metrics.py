"""
metrics.py

Standard performance/risk metrics used to evaluate a trading strategy.
These are the numbers a quant interviewer will ask you to explain, so each
one is computed explicitly rather than pulled from a library black box.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass
class PerformanceReport:
    total_return: float
    cagr: float
    annualized_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float
    num_trades: int

    def __str__(self) -> str:
        return (
            f"Total Return:      {self.total_return:8.2%}\n"
            f"CAGR:              {self.cagr:8.2%}\n"
            f"Annualized Vol:    {self.annualized_vol:8.2%}\n"
            f"Sharpe Ratio:      {self.sharpe:8.2f}\n"
            f"Sortino Ratio:     {self.sortino:8.2f}\n"
            f"Max Drawdown:      {self.max_drawdown:8.2%}\n"
            f"Calmar Ratio:      {self.calmar:8.2f}\n"
            f"Win Rate (days):   {self.win_rate:8.2%}\n"
            f"Number of Trades:  {self.num_trades:8d}\n"
        )


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    running_max = equity.cummax()
    return equity / running_max - 1.0


def compute_performance(returns: pd.Series, equity: pd.Series, positions: pd.Series,
                         risk_free_rate: float = 0.0) -> PerformanceReport:
    """
    returns: daily net strategy returns (post transaction costs)
    equity: cumulative equity curve
    positions: daily position series (-1, 0, +1) used to count trades
    """
    n_days = len(returns)
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    years = n_days / TRADING_DAYS_PER_YEAR
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan

    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = returns - daily_rf

    annualized_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS_PER_YEAR) if returns.std() > 0 else np.nan

    downside = returns[returns < 0]
    downside_std = downside.std() if len(downside) > 0 else np.nan
    sortino = (excess_returns.mean() / downside_std) * np.sqrt(TRADING_DAYS_PER_YEAR) if downside_std else np.nan

    drawdown = compute_drawdown_series(equity)
    max_drawdown = drawdown.min()

    calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else np.nan

    win_rate = (returns > 0).sum() / (returns != 0).sum() if (returns != 0).sum() > 0 else np.nan

    num_trades = int((positions.diff().abs() > 0).sum())

    return PerformanceReport(
        total_return=total_return,
        cagr=cagr,
        annualized_vol=annualized_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_drawdown,
        calmar=calmar,
        win_rate=win_rate,
        num_trades=num_trades,
    )
