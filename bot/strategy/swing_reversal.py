"""Multi-day template 4: short-term snap-back (daily bars), long only.

Buy a stock that closes near the bottom of its day (`ibs_entry`) and well below its recent
highs (the `band_days` average high minus `band_width` average daily ranges of `range_days`
days), but only while its price swings are not unusually wild (its `vol_days` volatility below
`vol_percentile` percent of its own past readings). Sell on a close above the previous day's
high or near the top of the day (`ibs_exit`), or after `max_hold_days`. Stop `stop_atr`
average daily ranges below the entry.

`most_traded` limits the rule to that many of the busiest stocks (by average traded value over
`traded_days` days, known the day before); 0 means the whole list. In testing the rule earned
its keep only in the 20 busiest stocks and nothing in the rest.

The short side was never tested, so it does not exist.
"""
from __future__ import annotations

from bot.strategy.base import LONG, Signal, Strategy
from bot.strategy.indicators import SymbolState


class SwingReversal(Strategy):
    kind = "swing_reversal"
    required = ("ibs_entry", "band_days", "range_days", "band_width", "vol_days", "vol_percentile",
                "ibs_exit", "max_hold_days", "stop_atr", "most_traded", "traded_days")
    steps = {"ibs_entry": 0.05, "band_width": 0.2, "ibs_exit": 0.05, "max_hold_days": 1, "stop_atr": 0.5}

    def __init__(self, direction: int, params: dict[str, float]):
        if direction != LONG:
            raise ValueError("swing_reversal is long only: remove its short side from strategies.yaml")
        super().__init__(direction, params)
        self.volatility_days = int(params["vol_days"])
        self.traded_rank_days = int(params["traded_days"]) if params["most_traded"] else 0

    def on_bar(self, s: SymbolState) -> Signal | None:
        p = self.params
        if self.traded_rank_days and (s.traded_rank is None or s.traded_rank > p["most_traded"]):
            return None
        ibs = s.ibs()
        highs, daily_range = s.average_high(int(p["band_days"])), s.average_range(int(p["range_days"]))
        swings, usual = s.volatility(self.volatility_days), s.usual_volatility(p["vol_percentile"])
        if ibs is None or highs is None or daily_range is None or swings is None or usual is None or s.atr is None:
            return None
        if not (ibs < p["ibs_entry"] and s.close < highs - p["band_width"] * daily_range and swings < usual):
            return None
        # Competing snap-backs: prefer the close nearest the day's low.
        return Signal(LONG, s.close - p["stop_atr"] * s.atr, None, "closed near the day's low, well below its recent highs",
                      max_hold_bars=int(p["max_hold_days"]), strength=-ibs)

    def describe(self) -> list[str]:
        p = self.params
        which = f"one of the {p['most_traded']:g} most traded stocks" if p["most_traded"] else "a stock"
        return [
            f"Buys {which} when it closes in the lowest {p['ibs_entry'] * 100:g}% of its day's range and well below "
            "its recent highs, unless its price swings are unusually wild.",
            f"Sells when it closes above the previous day's high or in the top {(1 - p['ibs_exit']) * 100:g}% of "
            f"its day's range, or after {p['max_hold_days']:g} days.",
            f"Keeps a protective stop {p['stop_atr']:g} average daily ranges below the entry price.",
        ]

    def should_exit(self, s: SymbolState) -> bool:
        yesterday_high, ibs = s.highest_high(1), s.ibs()
        return (yesterday_high is not None and s.close > yesterday_high) or (ibs is not None and ibs > self.params["ibs_exit"])
