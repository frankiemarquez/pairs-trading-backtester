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
    trade_win_rate: float = np.nan
    avg_trade_return: float = np.nan
    avg_holding_days: float = np.nan
    time_in_market: float = np.nan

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
            f"Round-trip Trades: {self.num_trades:8d}\n"
            f"Win Rate (trades): {self.trade_win_rate:8.2%}\n"
            f"Avg Trade Return:  {self.avg_trade_return:8.2%}\n"
            f"Avg Holding Days:  {self.avg_holding_days:8.1f}\n"
            f"Time in Market:    {self.time_in_market:8.2%}\n"
        )


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    running_max = equity.cummax()
    return equity / running_max - 1.0


def trade_returns(returns: pd.Series, positions: pd.Series) -> pd.DataFrame:
    """
    Splits the daily return series into individual round-trip trades.

    positions is the unlagged signal (decided at the close of t); the return
    on day t belongs to the position held from t-1, so a trade's days are the
    entry day (which carries the entry cost) plus every day the lagged
    position is non-zero (the last of which carries the exit cost).

    Returns one row per trade with its compounded return and holding days.
    """
    pos = positions.reindex(returns.index).fillna(0)
    prev = pos.shift(1).fillna(0)
    entry = (pos != 0) & (pos != prev)
    trade_id = entry.cumsum()
    in_trade = entry | (prev != 0)
    if not in_trade.any():
        return pd.DataFrame(columns=["trade_return", "holding_days"])
    grouped = pd.DataFrame({
        "r": returns[in_trade],
        "held": (prev[in_trade] != 0).astype(int),
        "id": trade_id[in_trade],
    }).groupby("id")
    return pd.DataFrame({
        "trade_return": grouped["r"].apply(lambda r: (1 + r).prod() - 1),
        "holding_days": grouped["held"].sum(),
    })


def compute_performance(returns: pd.Series, equity: pd.Series, positions: pd.Series,
                         risk_free_rate: float = 0.0) -> PerformanceReport:
    """
    returns: daily net strategy returns (post transaction costs)
    equity: cumulative equity curve
    positions: daily position series (-1, 0, +1) used to count trades

    num_trades counts round trips (one entry plus its exit). Win rate is
    reported both per day in the market and per trade; the per-trade number
    is the one people usually mean.
    """
    n_days = len(returns)
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    years = n_days / TRADING_DAYS_PER_YEAR
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else np.nan

    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = returns - daily_rf

    annualized_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (excess_returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS_PER_YEAR) if returns.std() > 0 else np.nan

    # Downside deviation: root-mean-square of the negative excess returns,
    # averaged over ALL days (positive days count as zero). Taking .std() of
    # only the negative days measures how spread out the losses are around
    # their own mean, which is not the same thing and inflates Sortino.
    downside_dev = np.sqrt((excess_returns.clip(upper=0) ** 2).mean())
    sortino = (excess_returns.mean() / downside_dev) * np.sqrt(TRADING_DAYS_PER_YEAR) if downside_dev > 0 else np.nan

    drawdown = compute_drawdown_series(equity)
    max_drawdown = drawdown.min()

    calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else np.nan

    win_rate = (returns > 0).sum() / (returns != 0).sum() if (returns != 0).sum() > 0 else np.nan

    trades = trade_returns(returns, positions)
    num_trades = len(trades)
    trade_win_rate = (trades["trade_return"] > 0).mean() if num_trades else np.nan
    avg_trade_return = trades["trade_return"].mean() if num_trades else np.nan
    avg_holding_days = trades["holding_days"].mean() if num_trades else np.nan
    time_in_market = (positions.reindex(returns.index).fillna(0).shift(1).fillna(0) != 0).mean()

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
        trade_win_rate=trade_win_rate,
        avg_trade_return=avg_trade_return,
        avg_holding_days=avg_holding_days,
        time_in_market=time_in_market,
    )
