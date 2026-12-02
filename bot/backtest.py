"""Replays past bars through the same engine that will trade live."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from bot.broker.base import ClosedTrade
from bot.broker.sim import SimBroker
from bot.config import Config
from bot.engine import Engine
from bot.learning.metrics import compute_metrics
from bot.memory.journal import NullJournal
from bot.risk import RiskManager
from bot.strategy.base import build_strategies

COLUMNS = ("symbol", "date", "minute", "ts", "open", "high", "low", "close", "volume")


class Replay:
    """Bars grouped by trading day, so any window of days can be replayed quickly."""

    def __init__(self, frame: pd.DataFrame):
        self.dates: list[str] = []
        self.days: list[list[tuple]] = []
        current = None
        for row in zip(*(frame[column].tolist() for column in COLUMNS)):
            if row[1] != current:
                current = row[1]
                self.dates.append(current)
                self.days.append([])
            self.days[-1].append(row)


@dataclass
class BacktestResult:
    label: str
    side: str  # long | short | both
    cost_profile: str
    trades: list[ClosedTrade]
    dates: list[str]
    daily: list[tuple[str, float]]
    decisions: list[tuple]
    metrics: dict


def strategy_params(cfg: Config) -> dict:
    return {name: strategy.model_dump() for name, strategy in cfg.strategies.items()}


def replay_window(
    cfg: Config,
    replay: Replay,
    *,
    first: int = 0,
    last: int | None = None,
    side: str = "both",
    cost_profile: str | None = None,
    journal: NullJournal | None = None,
    starting_equity: float | None = None,
) -> Engine:
    """Trade days [first, last) of the replay. Earlier days only warm up the indicators."""
    settings = cfg.settings.model_copy(deep=True)
    settings.risk.allow_long = settings.risk.allow_long and side in ("long", "both")
    settings.risk.allow_short = settings.risk.allow_short and side in ("short", "both")
    costs = settings.costs.profiles[cost_profile or settings.costs.profile]
    last = len(replay.dates) if last is None else last
    engine = Engine(
        broker=SimBroker(settings.account.starting_equity if starting_equity is None else starting_equity, costs),
        strategies=build_strategies(cfg.strategies),
        risk=RiskManager(settings.risk, settings.session, costs),
        journal=journal or NullJournal(),
        tradable=set(settings.universe.symbols),
        market_symbol=settings.universe.market_symbol,
        flatten_minute=settings.session.flatten_minute,
        trade_from=replay.dates[first] if 0 < first < len(replay.dates) else None,
        hold_overnight=settings.session.hold_overnight,
        market_filter_days=settings.market_filter.trend_days if settings.market_filter.enabled else None,
        rank_signals=settings.rank_signals,
    )
    if first < last:
        for day in replay.days[max(0, first - settings.data.warmup_days):last]:
            for row in day:
                engine.on_bar(*row)
        engine.end_session(final=True)
    return engine


def run_backtest(
    cfg: Config,
    data: pd.DataFrame | Replay,
    *,
    side: str = "both",
    cost_profile: str | None = None,
    journal: NullJournal | None = None,
    label: str = "backtest",
    first: int = 0,
    last: int | None = None,
) -> BacktestResult:
    """`side` limits trading to long, short or both; `cost_profile` picks the cost model."""
    replay = data if isinstance(data, Replay) else Replay(data)
    journal = journal or NullJournal()
    settings = cfg.settings
    profile = cost_profile or settings.costs.profile
    journal.start_run("backtest", label, profile, settings.model_dump_json(), strategy_params(cfg))
    engine = replay_window(cfg, replay, first=first, last=last, side=side, cost_profile=profile, journal=journal)
    dates = [date for date, _ in engine.daily]
    metrics = compute_metrics(engine.trades, dates, settings.account.starting_equity, settings.goal, engine.daily)
    journal.finish_run(metrics)
    return BacktestResult(label, side, profile, engine.trades, dates, engine.daily, engine.decisions, metrics)


def buy_and_hold(replay: Replay, symbols: list[str], start_equity: float, first: int = 0, last: int | None = None) -> dict:
    """Yardstick: split the account equally across `symbols` at the first open and never trade
    again. No costs. A trading system on the same stocks should be judged against this."""
    last = len(replay.dates) if last is None else last
    wanted, shares, price = set(symbols), {}, {}
    curve = []
    for day in replay.days[first:last]:
        for symbol, _, _, _, open_, _, _, close, _ in day:
            if symbol in wanted:
                if symbol not in shares:
                    shares[symbol] = start_equity / len(wanted) / open_
                price[symbol] = close
        idle = start_equity / len(wanted) * (len(wanted) - len(shares))  # cash for stocks with no bars yet
        curve.append(sum(shares[s] * price[s] for s in shares) + idle)
    peak, drawdown = start_equity, 0.0
    for value in curve:
        peak = max(peak, value)
        drawdown = max(drawdown, (peak - value) / peak)
    end = curve[-1] if curve else start_equity
    return {"return_pct": (end / start_equity - 1) * 100, "max_drawdown_pct": drawdown * 100, "end_equity": end}


def run_comparison(
    cfg: Config, frame: pd.DataFrame, journal: NullJournal | None = None, first: int = 0, last: int | None = None,
    label_prefix: str = "",
) -> list[BacktestResult]:
    """Long-only, short-only and both, under every cost profile in the config.
    `label_prefix` names the system and kind of test, for example "swing final exam: "."""
    replay = Replay(frame)
    results = []
    for profile in cfg.settings.costs.profiles:
        for side in ("long", "short", "both"):
            results.append(run_backtest(cfg, replay, side=side, cost_profile=profile, journal=journal,
                                        label=f"{label_prefix}{side} / {profile}", first=first, last=last))
    return results
