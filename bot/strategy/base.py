"""Strategy interface. One strategy instance trades one direction with its own parameters."""
from __future__ import annotations

from dataclasses import dataclass

from bot.config import StrategyCfg
from bot.strategy.indicators import SymbolState

LONG, SHORT = 1, -1


@dataclass(slots=True)
class Signal:
    direction: int  # LONG or SHORT
    stop: float
    target: float | None
    reason: str
    max_hold_bars: int | None = None  # exit after this many bars if nothing else ended the trade
    strength: float = 0.0  # when signals compete for free slots, the highest goes first


class Strategy:
    kind = "base"
    required: tuple[str, ...] = ()
    steps: dict[str, float] = {}  # grid spacing the tuner uses for each tunable parameter
    # Above 0: the engine keeps every symbol's volatility history over this many days
    # (SymbolState.usual_volatility). It costs time on every bar, so it is off unless a rule needs it.
    volatility_days = 0
    # Above 0: at the start of each day the engine ranks the tradable symbols by their average
    # traded value over this many days (SymbolState.traded_rank), for rules that only want the busiest.
    traded_rank_days = 0

    def __init__(self, direction: int, params: dict[str, float]):
        missing = [key for key in self.required if key not in params]
        if missing:
            raise ValueError(f"{self.kind}: missing parameters {missing}")
        self.direction = direction
        self.params = params
        self.name = f"{self.kind}_{'long' if direction == LONG else 'short'}"

    def on_bar(self, s: SymbolState) -> Signal | None:
        """Called once per completed bar. Return a Signal to propose a trade, else None."""
        raise NotImplementedError

    def describe(self) -> list[str]:
        """The rule in plain sentences, for the dashboard."""
        settings = ", ".join(f"{key} {value:g}" for key, value in self.params.items())
        return [f"{self.name.replace('_', ' ')} ({settings})."]

    def should_exit(self, s: SymbolState) -> bool:
        """Called once per completed bar while this strategy has a position in the symbol.
        True closes it at the next bar's open. Stops and targets work without this."""
        return False


def strategy_class(kind: str) -> type[Strategy]:
    from bot.strategy.orb import OpeningRangeBreakout
    from bot.strategy.swing_breakout import SwingBreakout
    from bot.strategy.swing_gap import SwingGap
    from bot.strategy.swing_pullback import SwingPullback
    from bot.strategy.swing_reversal import SwingReversal
    from bot.strategy.vwap_reversion import VwapReversion

    classes = (OpeningRangeBreakout, VwapReversion, SwingBreakout, SwingPullback, SwingGap, SwingReversal)
    registry = {cls.kind: cls for cls in classes}
    if kind not in registry:
        raise ValueError(f"unknown strategy '{kind}' in strategies.yaml")
    return registry[kind]


def build_strategies(configs: dict[str, StrategyCfg]) -> list[Strategy]:
    out: list[Strategy] = []
    for kind, cfg in configs.items():
        cls = strategy_class(kind)
        if not cfg.enabled:
            continue
        for direction, side in ((LONG, cfg.long), (SHORT, cfg.short)):
            if side is not None and side.enabled:
                out.append(cls(direction, dict(side.params)))
    return out
