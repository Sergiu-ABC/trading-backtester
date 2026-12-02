"""Template 1: opening-range breakout.

The first `range_minutes` of the day define a high and a low. A bar closing above the high
is a long signal, below the low a short signal. Stop at the other side of the range,
target at `target_r` times the risk. At most one signal per stock per day.
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class _Day:
    __slots__ = ("date", "high", "low", "done")

    def __init__(self, date: str):
        self.date = date
        self.high = float("-inf")
        self.low = float("inf")
        self.done = False


class OpeningRangeBreakout(Strategy):
    kind = "orb"
    required = ("range_minutes", "target_r", "min_rvol", "min_range_pct", "max_range_pct", "cutoff_minute")
    steps = {"range_minutes": 5, "target_r": 0.25, "min_rvol": 0.1, "min_range_pct": 0.05,
             "max_range_pct": 0.25, "cutoff_minute": 15}

    def __init__(self, direction: int, params: dict[str, float]):
        super().__init__(direction, params)
        self._days: dict[str, _Day] = {}

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        day = self._days.get(s.symbol)
        if day is None or day.date != s.date:
            day = self._days[s.symbol] = _Day(s.date)
        if s.minute < p["range_minutes"]:
            day.high = max(day.high, s.high)
            day.low = min(day.low, s.low)
            return None
        if day.done or s.minute > p["cutoff_minute"] or day.low <= 0 or s.prev_bar_close is None:
            return None
        width_pct = (day.high - day.low) / day.low * 100
        if not p["min_range_pct"] <= width_pct <= p["max_range_pct"]:
            day.done = True
            return None
        if self.direction == LONG:
            crossed = s.prev_bar_close <= day.high < s.close
            stop = day.low
        else:
            crossed = s.prev_bar_close >= day.low > s.close
            stop = day.high
        if not crossed:
            return None
        if p["min_rvol"] > 0 and (s.rvol is None or s.rvol < p["min_rvol"]):
            return None
        day.done = True
        target = s.close + p["target_r"] * (s.close - stop)
        return Signal(self.direction, stop, target, f"close broke the {int(p['range_minutes'])}-minute range")
