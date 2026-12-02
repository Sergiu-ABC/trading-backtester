"""Multi-day template 3: big news jump (daily bars).

Long when a stock opens at least `gap_pct` above yesterday's close on unusually heavy volume
(`min_rvol` times its recent average) and does not fade: it closes at or above its open.
Enter at the next open, stop under the jump day's low, leave after `max_hold_days`.
Short is the mirror: a gap down on heavy volume that closes at or below its open.
No news feed is needed; the price and volume jump is the signal (earnings are the usual cause).
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class SwingGap(Strategy):
    kind = "swing_gap"
    required = ("gap_pct", "min_rvol", "max_hold_days")
    steps = {"gap_pct": 0.5, "min_rvol": 0.25, "max_hold_days": 1}

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        if s.gap_pct is None or s.rvol is None:
            return None
        if s.gap_pct * self.direction < p["gap_pct"] or s.rvol < p["min_rvol"]:
            return None
        if (s.close - s.day_open) * self.direction < 0:
            return None  # the jump faded during the day
        stop = s.day_low if self.direction == LONG else s.day_high
        way = "up" if self.direction == LONG else "down"
        return Signal(self.direction, stop, None, f"gapped {way} {abs(s.gap_pct):.1f}% on {s.rvol:.1f}x volume and held",
                      max_hold_bars=int(p["max_hold_days"]), strength=abs(s.gap_pct) * s.rvol)
