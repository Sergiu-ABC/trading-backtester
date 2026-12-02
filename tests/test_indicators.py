import pytest

from bot.strategy.base import LONG, SHORT
from bot.strategy.indicators import SymbolState
from bot.strategy.orb import OpeningRangeBreakout

ORB = {"range_minutes": 15, "target_r": 2.0, "min_rvol": 0, "min_range_pct": 0.3, "max_range_pct": 3.0, "cutoff_minute": 120}


def test_vwap_matches_hand_calculation():
    s = SymbolState("AAA")
    s.update("2024-01-02", 0, None, 10, 12, 9, 11, 100)   # typical price 10.667
    s.update("2024-01-02", 5, None, 11, 13, 11, 12, 300)  # typical price 12.0
    expected = ((12 + 9 + 11) / 3 * 100 + (13 + 11 + 12) / 3 * 300) / 400
    assert s.vwap == pytest.approx(expected)
    assert s.prev_bar_close == 11
    assert s.cum_volume == 400
    assert s.vwap_sigma > 0


def test_gap_and_day_reset():
    s = SymbolState("AAA")
    s.update("2024-01-02", 0, None, 100, 101, 99, 100, 10)
    assert s.gap_pct is None and s.prev_bar_close is None
    s.update("2024-01-03", 0, None, 102, 103, 101, 102, 10)
    assert s.gap_pct == pytest.approx(2.0)
    assert s.bars_today == 1 and s.cum_volume == 10
    assert s.prev_bar_close is None  # yesterday's last bar is not "the previous bar today"


def _feed(strategy, bars):
    s = SymbolState("AAA")
    signals = []
    for minute, o, h, l, c in bars:
        s.update("2024-01-02", minute, None, o, h, l, c, 1000)
        signals.append(strategy.on_bar(s))
    return signals


def test_orb_long_signals_once_on_breakout():
    bars = [
        (0, 100, 100.6, 99.8, 100.2), (5, 100.2, 100.8, 100.0, 100.5), (10, 100.5, 101.0, 100.3, 100.7),
        (15, 100.7, 100.9, 100.5, 100.8),   # inside the range (high 101.0, low 99.8)
        (20, 100.8, 101.4, 100.7, 101.3),   # closes above 101.0 -> signal
        (25, 101.3, 101.9, 101.2, 101.8),   # still above, but only one signal per day
    ]
    signals = _feed(OpeningRangeBreakout(LONG, ORB), bars)
    assert [sig is not None for sig in signals] == [False, False, False, False, True, False]
    signal = signals[4]
    assert signal.direction == LONG
    assert signal.stop == pytest.approx(99.8)
    assert signal.target == pytest.approx(101.3 + 2.0 * (101.3 - 99.8))


def test_orb_short_mirrors_long():
    bars = [
        (0, 100, 100.6, 99.8, 100.2), (5, 100.2, 100.8, 100.0, 100.5), (10, 100.5, 101.0, 100.3, 100.7),
        (15, 100.7, 100.8, 99.5, 99.6),     # closes below 99.8 -> short signal
    ]
    signals = _feed(OpeningRangeBreakout(SHORT, ORB), bars)
    signal = signals[3]
    assert signal is not None and signal.direction == SHORT
    assert signal.stop == pytest.approx(101.0)
    assert signal.target < 99.6
    assert _feed(OpeningRangeBreakout(LONG, ORB), bars)[3] is None
