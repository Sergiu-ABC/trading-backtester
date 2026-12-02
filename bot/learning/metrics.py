"""The goal. One score, computed the same way everywhere (backtest, tuning, review).

Score = average daily profit after all costs, divided by how much daily results swing,
scaled to a year (the Sharpe ratio). A positive score that breaks a hard condition
(drawdown too deep, too few trades) becomes 0.
"""
from __future__ import annotations

from math import sqrt
from statistics import fmean, pstdev

from bot.broker.base import ClosedTrade
from bot.config import Goal

TRADING_DAYS = 252


def _max_drawdown(start: float, values) -> float:
    peak, worst = start, 0.0
    for value in values:
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak if peak > 0 else 0.0)
    return worst


def compute_metrics(
    trades: list[ClosedTrade],
    dates: list[str],
    start_equity: float,
    goal: Goal,
    daily: list[tuple[str, float]] | None = None,
) -> dict:
    """`dates` is every session in the test, including days with no trades. `daily` is the
    account value at the end of each of those days, open positions included; without it the
    daily results are rebuilt from closed trades."""
    count = len(trades)
    net = sum(t.net for t in trades)
    gross = sum(t.gross for t in trades)
    wins = [t.net for t in trades if t.net > 0]
    losses = [-t.net for t in trades if t.net < 0]

    if daily:
        curve = [equity for _, equity in daily]
    else:
        by_day = dict.fromkeys(dates, 0.0)
        for t in trades:
            by_day[t.date] = by_day.get(t.date, 0.0) + t.net
        curve, running = [], start_equity
        for pnl in by_day.values():
            running += pnl
            curve.append(running)
    returns = [(b - a) / a if a > 0 else 0.0 for a, b in zip([start_equity, *curve], curve)]
    spread = pstdev(returns) if len(returns) > 1 else 0.0
    sharpe = fmean(returns) / spread * sqrt(TRADING_DAYS) if spread > 0 else 0.0
    from bot.learning.significance import probabilistic_sharpe

    above_zero = probabilistic_sharpe(returns)

    # Drawdown: the worse of trade-by-trade (catches falls inside one day) and day-by-day
    # (catches falls in positions that are still open).
    running, after_each_trade = start_equity, []
    for t in sorted(trades, key=lambda t: str(t.exit_ts)):
        running += t.net
        after_each_trade.append(running)
    max_drawdown_pct = max(_max_drawdown(start_equity, after_each_trade), _max_drawdown(start_equity, curve)) * 100

    broken = []
    if max_drawdown_pct > goal.max_drawdown_pct:
        broken.append(f"drawdown {max_drawdown_pct:.1f}% is above the {goal.max_drawdown_pct:g}% limit")
    if count < goal.min_trades:
        broken.append(f"{count} trades is fewer than the {goal.min_trades} required")
    score = 0.0 if broken and sharpe > 0 else sharpe

    return {
        "trades": count,
        "win_rate_pct": len(wins) / count * 100 if count else 0.0,
        "net": net,
        "gross": gross,
        "costs": gross - net,
        "return_pct": net / start_equity * 100,
        "avg_net": net / count if count else 0.0,
        "avg_r": fmean(t.r_multiple for t in trades) if count else 0.0,
        "profit_factor": sum(wins) / sum(losses) if losses else (float("inf") if wins else 0.0),
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe": sharpe,
        # Judging this one test alone: chance (%) that the true result is above zero.
        # It does NOT allow for how many variants were tried; `bot significance` does that.
        "above_zero_pct": above_zero * 100 if above_zero is not None else None,
        "score": score,
        "goal_met": not broken,
        "goal_broken": broken,
    }
