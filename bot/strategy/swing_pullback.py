"""Multi-day template 2: pullback inside a trend (daily bars).

Long when the stock is above its `trend_days` average (an uptrend) but has just dropped
sharply (2-day RSI below `rsi_entry`). Short is the mirror: below the average and sharply up.
Exit when price closes back beyond its `exit_ma_days` average, or after `max_hold_days`.
Stop `stop_atr` average daily ranges away.
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class SwingPullback(Strategy):
    kind = "swing_pullback"
    required = ("trend_days", "rsi_entry", "exit_ma_days", "stop_atr", "max_hold_days")
    steps = {"trend_days": 25, "rsi_entry": 5, "exit_ma_days": 1, "stop_atr": 0.5, "max_hold_days": 1}

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        trend, rsi = s.sma(int(p["trend_days"])), s.rsi(2)
        if trend is None or rsi is None or s.atr is None:
            return None
        if self.direction == LONG:
            if not (s.close > trend and rsi < p["rsi_entry"]):
                return None
            reason = "sharp drop inside an uptrend"
        else:
            if not (s.close < trend and rsi > 100 - p["rsi_entry"]):
                return None
            reason = "sharp rise inside a downtrend"
        stop = s.close - self.direction * p["stop_atr"] * s.atr
        # Competing pullbacks: prefer the sharpest one.
        return Signal(self.direction, stop, None, reason, max_hold_bars=int(p["max_hold_days"]),
                      strength=(50 - rsi) * self.direction)

    def should_exit(self, s: SymbolState) -> bool:
        average = s.sma(int(self.params["exit_ma_days"]))
        return average is not None and (s.close - average) * self.direction > 0
