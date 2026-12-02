"""Running indicators for one symbol, updated one bar at a time so nothing can see the future."""
from __future__ import annotations

from bisect import insort
from collections import deque
from itertools import islice
from math import sqrt


def _scatter(prices: list[float]) -> float:
    """Standard deviation of the day-to-day moves in `prices`, in percent."""
    moves = [(b / a - 1) * 100 for a, b in zip(prices, prices[1:])]
    mean = sum(moves) / len(moves)
    return sqrt(sum((move - mean) ** 2 for move in moves) / (len(moves) - 1))


class SymbolState:
    """Today's bars so far for one symbol, plus the little history the indicators need."""

    def __init__(self, symbol: str, atr_days: int = 14, rvol_days: int = 10, history_days: int = 260,
                 volatility_days: int = 0):
        self.symbol = symbol
        # Above 0 only when a rule asks for it: the volatility over this many days is then
        # recorded for every completed day, sorted, so today's can be compared with the whole past.
        self._volatility_days = volatility_days
        self._volatility_history: list[float] = []
        # Completed days only (today is not in these until tomorrow's first bar).
        self.closes: deque[float] = deque(maxlen=history_days)
        self.highs: deque[float] = deque(maxlen=history_days)
        self.lows: deque[float] = deque(maxlen=history_days)
        self.traded: deque[float] = deque(maxlen=history_days)   # money that changed hands: close x volume
        # Set by the engine at the start of each day, only when a rule asks for it: this symbol's
        # place among the tradable symbols by recent traded value, 1 = the most traded.
        self.traded_rank: int | None = None
        self._ranges: deque[float] = deque(maxlen=atr_days)
        self._cum_volume_history: dict[int, deque[float]] = {}
        self._rvol_days = rvol_days
        self.prev_day_close: float | None = None
        self.date: str | None = None
        self.bars_today = 0
        self.minute = 0
        self.ts = None
        self.open = self.high = self.low = self.close = self.volume = 0.0
        self.prev_bar_close: float | None = None  # previous bar today
        self.day_open = 0.0
        self.day_high = float("-inf")
        self.day_low = float("inf")
        self.cum_volume = 0.0
        self._pv = 0.0
        self._p2v = 0.0
        self.vwap = 0.0
        self.vwap_sigma = 0.0  # volume-weighted standard deviation of price around VWAP
        self.gap_pct: float | None = None  # today's open vs yesterday's close
        self.atr: float | None = None  # average daily true range over the last days
        self.rvol: float | None = None  # volume so far today vs the usual at this time

    def update(self, date: str, minute: int, ts, o: float, h: float, l: float, c: float, v: float) -> None:
        if date != self.date:
            self._roll_day(date, o)
        self.prev_bar_close = self.close if self.bars_today else None
        self.minute, self.ts = minute, ts
        self.open, self.high, self.low, self.close, self.volume = o, h, l, c, v
        self.day_high = max(self.day_high, h)
        self.day_low = min(self.day_low, l)
        typical = (h + l + c) / 3
        self.cum_volume += v
        self._pv += typical * v
        self._p2v += typical * typical * v
        if self.cum_volume > 0:
            self.vwap = self._pv / self.cum_volume
            self.vwap_sigma = sqrt(max(self._p2v / self.cum_volume - self.vwap**2, 0.0))
        else:
            self.vwap, self.vwap_sigma = c, 0.0
        history = self._cum_volume_history.setdefault(minute, deque(maxlen=self._rvol_days))
        usual = sum(history) / len(history) if len(history) >= 3 else 0.0
        self.rvol = self.cum_volume / usual if usual > 0 else None
        history.append(self.cum_volume)
        self.bars_today += 1

    def _roll_day(self, date: str, first_open: float) -> None:
        if self.date is not None and self.bars_today:
            true_range = self.day_high - self.day_low
            if self.prev_day_close is not None:
                true_range = max(
                    true_range, abs(self.day_high - self.prev_day_close), abs(self.day_low - self.prev_day_close)
                )
            self._ranges.append(true_range)
            self.prev_day_close = self.close
            self.closes.append(self.close)
            self.highs.append(self.day_high)
            self.lows.append(self.day_low)
            self.traded.append(self.close * self.cum_volume)
            days = self._volatility_days
            if days and len(self.closes) > days:
                insort(self._volatility_history, _scatter(list(islice(self.closes, len(self.closes) - days - 1, None))))
        self.date = date
        self.bars_today = 0
        self.day_open = first_open
        self.day_high, self.day_low = float("-inf"), float("inf")
        self.cum_volume = self._pv = self._p2v = 0.0
        self.gap_pct = (first_open / self.prev_day_close - 1) * 100 if self.prev_day_close else None
        self.atr = sum(self._ranges) / len(self._ranges) if len(self._ranges) >= 3 else None

    # --- multi-day indicators (None until there is enough history) -------------------------
    def sma(self, days: int) -> float | None:
        """Average close over the last `days` days, today's latest price included."""
        if len(self.closes) < days - 1:
            return None
        return (sum(islice(reversed(self.closes), days - 1)) + self.close) / days

    def highest_high(self, days: int) -> float | None:
        """Highest high of the previous `days` completed days (today excluded)."""
        return max(islice(reversed(self.highs), days)) if len(self.highs) >= days else None

    def lowest_low(self, days: int) -> float | None:
        """Lowest low of the previous `days` completed days (today excluded)."""
        return min(islice(reversed(self.lows), days)) if len(self.lows) >= days else None

    def change_pct(self, days: int) -> float | None:
        """Price change over the last `days` days, in percent."""
        return (self.close / self.closes[-days] - 1) * 100 if len(self.closes) >= days else None

    def rsi(self, days: int = 2) -> float | None:
        """Share of the last `days` daily moves that was upward, 0-100 (simple RSI, today included)."""
        if len(self.closes) < days:
            return None
        series = [*reversed(list(islice(reversed(self.closes), days))), self.close]
        gains = sum(max(b - a, 0.0) for a, b in zip(series, series[1:]))
        losses = sum(max(a - b, 0.0) for a, b in zip(series, series[1:]))
        return 50.0 if gains + losses == 0 else 100 * gains / (gains + losses)

    def ibs(self) -> float | None:
        """Where the latest price sits inside today's range: 0 = at the low, 1 = at the high."""
        spread = self.day_high - self.day_low
        return (self.close - self.day_low) / spread if spread > 0 else None

    def average_high(self, days: int) -> float | None:
        """Average daily high over the last `days` days, today included."""
        if len(self.highs) < days - 1:
            return None
        return (sum(islice(reversed(self.highs), days - 1)) + self.day_high) / days

    def average_range(self, days: int) -> float | None:
        """Average distance between the daily high and low over the last `days` days, today included."""
        if len(self.highs) < days - 1:
            return None
        earlier = sum(h - l for h, l in islice(zip(reversed(self.highs), reversed(self.lows)), days - 1))
        return (earlier + self.day_high - self.day_low) / days

    def average_traded_value(self, days: int) -> float | None:
        """Average money that changed hands per day (close x volume) over the last `days` days, today included."""
        if len(self.traded) < days - 1:
            return None
        return (sum(islice(reversed(self.traded), days - 1)) + self.close * self.cum_volume) / days

    def volatility(self, days: int) -> float | None:
        """How widely the last `days` daily moves scatter (standard deviation, in percent), today included."""
        if days < 2 or len(self.closes) < days:
            return None
        return _scatter([*reversed(list(islice(reversed(self.closes), days))), self.close])

    def usual_volatility(self, percentile: float, min_days: int = 252) -> float | None:
        """The level that `percentile` percent of this symbol's past volatility readings stayed
        below (completed days only). None unless the history is being kept and has `min_days` readings."""
        history = self._volatility_history
        if len(history) < max(min_days, 1):
            return None
        position = (len(history) - 1) * percentile / 100
        low = int(position)
        high = min(low + 1, len(history) - 1)
        return history[low] + (history[high] - history[low]) * (position - low)


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def snapshot(s: SymbolState, market: SymbolState | None) -> dict:
    """The conditions at the moment of a decision, stored in the journal for later learning."""
    features = {
        "minute": s.minute,
        "gap_pct": _round(s.gap_pct),
        "rvol": _round(s.rvol),
        "atr_pct": _round(s.atr / s.close * 100 if s.atr else None),
        "vwap_dist_sigma": _round((s.close - s.vwap) / s.vwap_sigma if s.vwap_sigma > 0 else None),
        "day_change_pct": _round((s.close / s.day_open - 1) * 100),
    }
    if market is not None and market.date == s.date and market.bars_today:
        features["market_change_pct"] = _round((market.close / market.day_open - 1) * 100)
        features["market_above_vwap"] = market.close > market.vwap
    return features
