"""Template 2: return to VWAP.

When price has stretched `band_sigma` standard deviations away from the day's
volume-weighted average price and a bar closes back inside that band, trade toward VWAP:
long from below, short from above. Target is VWAP, stop is `stop_sigma` beyond the entry.
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class VwapReversion(Strategy):
    kind = "vwap_reversion"
    required = ("band_sigma", "stop_sigma", "min_minute", "cutoff_minute", "max_trades_per_day", "min_sigma_pct")
    steps = {"band_sigma": 0.25, "stop_sigma": 0.25, "min_minute": 15, "cutoff_minute": 30,
             "max_trades_per_day": 1, "min_sigma_pct": 0.05}

    def __init__(self, direction: int, params: dict[str, float]):
        super().__init__(direction, params)
        self._signals_today: dict[str, tuple[str, int]] = {}  # symbol -> (date, count)

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        if not p["min_minute"] <= s.minute <= p["cutoff_minute"] or s.prev_bar_close is None:
            return None
        sigma = s.vwap_sigma
        if sigma <= 0 or sigma / s.close * 100 < p["min_sigma_pct"]:
            return None
        date, count = self._signals_today.get(s.symbol, (s.date, 0))
        if date != s.date:
            count = 0
        if count >= p["max_trades_per_day"]:
            return None
        band = s.vwap - self.direction * p["band_sigma"] * sigma
        if self.direction == LONG:
            turned = s.prev_bar_close < band <= s.close < s.vwap
        else:
            turned = s.prev_bar_close > band >= s.close > s.vwap
        if not turned:
            return None
        self._signals_today[s.symbol] = (s.date, count + 1)
        stop = s.close - self.direction * p["stop_sigma"] * sigma
        return Signal(self.direction, stop, s.vwap, f"closed back inside the {p['band_sigma']:g}-sigma VWAP band")
