"""Multi-day template 1: trend breakout (daily bars).

Long when today closes above the highest high of the previous `entry_days` days; short when
it closes below their lowest low. Stop `stop_atr` average daily ranges away. The trade is
closed when price closes beyond the opposite `exit_days` extreme, so winners are left to run.
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class SwingBreakout(Strategy):
    kind = "swing_breakout"
    required = ("entry_days", "exit_days", "stop_atr")
    steps = {"entry_days": 5, "exit_days": 5, "stop_atr": 0.5}

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        days = int(p["entry_days"])
        level = s.highest_high(days) if self.direction == LONG else s.lowest_low(days)
        if level is None or s.atr is None:
            return None
        if (s.close - level) * self.direction <= 0:
            return None
        stop = s.close - self.direction * p["stop_atr"] * s.atr
        side = "high" if self.direction == LONG else "low"
        # Competing breakouts: prefer the stock with the strongest half-year move in our direction.
        strength = (s.change_pct(126) or 0.0) * self.direction
        return Signal(self.direction, stop, None, f"closed beyond the {days}-day {side}", strength=strength)

    def describe(self) -> list[str]:
        p = self.params
        if self.direction == LONG:
            return [
                f"Buys a stock when it closes above its highest price of the previous {p['entry_days']:g} days.",
                f"Sells when it closes below its lowest price of the previous {p['exit_days']:g} days.",
                f"Keeps a protective stop {p['stop_atr']:g} average daily ranges below the entry price.",
            ]
        return [
            f"Sells a stock short when it closes below its lowest price of the previous {p['entry_days']:g} days.",
            f"Buys it back when it closes above its highest price of the previous {p['exit_days']:g} days.",
            f"Keeps a protective stop {p['stop_atr']:g} average daily ranges above the entry price.",
        ]

    def should_exit(self, s: SymbolState) -> bool:
        days = int(self.params["exit_days"])
        level = s.lowest_low(days) if self.direction == LONG else s.highest_high(days)
        return level is not None and (s.close - level) * self.direction < 0
