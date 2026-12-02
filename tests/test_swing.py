"""Multi-day ("swing") trading: positions held across days, exits at the next open."""
import pandas as pd
import pytest

from bot.backtest import Replay, run_backtest
from bot.broker.base import Order
from bot.broker.sim import SimBroker
from bot.config import load_config, merge
from bot.data.store import build_frame
from bot.data.synthetic import generate
from bot.learning.metrics import compute_metrics
from bot.learning.tuner import Unit, tune_step, walk_forward
from bot.strategy.base import LONG, SHORT
from bot.strategy.indicators import SymbolState
from bot.strategy.swing_breakout import SwingBreakout
from bot.strategy.swing_pullback import SwingPullback
from tests.conftest import MARKET, SYMBOLS, make_config

BREAKOUT = {"entry_days": 20, "exit_days": 10, "stop_atr": 3.0}
PULLBACK = {"trend_days": 50, "rsi_entry": 10, "exit_ma_days": 5, "stop_atr": 3.0, "max_hold_days": 4}


def swing_config():
    cfg = make_config(max_open_positions=6, max_position_pct=25)
    s = cfg.settings
    s.session.hold_overnight = True
    s.session.entry_start_minute = 0
    s.rank_signals = True
    s.data.warmup_days = 60
    s.costs.profiles["cfd"].overnight_financing_pct_per_year = 7.3
    full = make_config().model_dump()
    full["strategies"] = {
        "swing_breakout": {"long": {"params": BREAKOUT}, "short": {"params": BREAKOUT},
                           "bounds": {"entry_days": [20, 100], "exit_days": [10, 50], "stop_atr": [1.5, 5.0]}},
        "swing_pullback": {"long": {"params": PULLBACK}, "short": {"params": PULLBACK},
                           "bounds": {"trend_days": [50, 200], "rsi_entry": [5, 30], "exit_ma_days": [3, 10],
                                      "stop_atr": [1.5, 5.0], "max_hold_days": [3, 15]}},
    }
    full["settings"] = s.model_dump()
    return type(cfg)(**full)


def daily_frame(cfg, days=400, seed=3):
    session = cfg.settings.session
    return build_frame(generate([MARKET, *SYMBOLS], days, session.length_minutes, session, seed=seed), session, MARKET)


@pytest.fixture(scope="module")
def frame():
    return daily_frame(swing_config())


def _days(state, rows):
    for number, (o, h, l, c) in enumerate(rows):
        state.update(f"2024-01-{number + 1:02d}", 0, None, o, h, l, c, 1000)


# --- indicators --------------------------------------------------------------------------
def test_multi_day_indicators_by_hand():
    s = SymbolState("AAA")
    _days(s, [(10, 11, 9, 10), (10, 12, 10, 11), (11, 13, 10, 12), (12, 12, 8, 9)])
    assert list(s.closes) == [10, 11, 12]           # completed days only
    assert s.sma(3) == pytest.approx((11 + 12 + 9) / 3)
    assert s.highest_high(3) == 13 and s.lowest_low(2) == 10   # today (high 12, low 8) is excluded
    assert s.rsi(2) == pytest.approx(100 * 1 / 4)   # moves: +1 then -3
    assert s.sma(10) is None and s.highest_high(4) is None


# --- strategies --------------------------------------------------------------------------
def test_breakout_enters_on_new_high_and_exits_below_recent_low():
    s = SymbolState("AAA")
    _days(s, [(100, 101, 99, 100)] * 21)
    long, short = SwingBreakout(LONG, BREAKOUT), SwingBreakout(SHORT, BREAKOUT)
    assert long.on_bar(s) is None                   # inside the range
    s.update("2024-02-01", 0, None, 100, 103, 100, 102.5, 1000)
    signal = long.on_bar(s)
    assert signal.direction == LONG and signal.target is None
    assert signal.stop == pytest.approx(102.5 - 3.0 * s.atr)
    assert short.on_bar(s) is None
    assert not long.should_exit(s)
    s.update("2024-02-02", 0, None, 102, 102, 98, 98.5, 1000)   # closes below the 10-day low of 99
    assert long.should_exit(s)
    assert short.on_bar(s).direction == SHORT


def test_pullback_needs_trend_and_sharp_move():
    s = SymbolState("AAA")
    rows = [(100 + i * 0.5, 101 + i * 0.5, 99.5 + i * 0.5, 100.5 + i * 0.5) for i in range(55)]  # steady uptrend
    _days(s, rows[:31])
    for number, row in enumerate(rows[31:]):
        s.update(f"2024-02-{number + 1:02d}", 0, None, *row, 1000)
    long, short = SwingPullback(LONG, PULLBACK), SwingPullback(SHORT, PULLBACK)
    assert long.on_bar(s) is None                   # uptrend but no pullback (RSI is 100)
    s.update("2024-03-01", 0, None, 127, 127, 124, 124.5, 1000)
    s.update("2024-03-02", 0, None, 124.5, 125, 122, 122.5, 1000)   # two sharp down days, still above the average
    signal = long.on_bar(s)
    assert signal is not None and signal.max_hold_bars == 4 and signal.stop < 122.5
    assert short.on_bar(s) is None                  # not a downtrend
    assert not long.should_exit(s)
    s.update("2024-03-03", 0, None, 123, 127, 123, 126.5, 1000)     # back above the 5-day average
    assert long.should_exit(s)


def test_gap_rule_needs_a_big_gap_heavy_volume_and_no_fade():
    from bot.strategy.swing_gap import SwingGap

    params = {"gap_pct": 4.0, "min_rvol": 2.0, "max_hold_days": 10}

    def state_after(o, h, l, c, volume):
        s = SymbolState("AAA")
        _days(s, [(100, 101, 99, 100)] * 5)
        s.update("2024-02-01", 0, None, o, h, l, c, volume)
        return s

    long, short = SwingGap(LONG, params), SwingGap(SHORT, params)
    s = state_after(105, 108, 104, 107, 3000)       # +5% gap, 3x volume, closed above the open
    signal = long.on_bar(s)
    assert signal.direction == LONG and signal.stop == 104 and signal.max_hold_bars == 10
    assert short.on_bar(s) is None
    assert long.on_bar(state_after(103, 106, 102, 105, 3000)) is None    # gap too small (+3%)
    assert long.on_bar(state_after(105, 108, 104, 107, 1500)) is None    # volume too light (1.5x)
    assert long.on_bar(state_after(105, 106, 101, 102, 3000)) is None    # faded: closed below the open
    s = state_after(95, 96, 92, 93, 3000)           # -5% gap that kept falling
    signal = short.on_bar(s)
    assert signal.direction == SHORT and signal.stop == 96
    assert long.on_bar(s) is None


REVERSAL = {"ibs_entry": 0.15, "band_days": 10, "range_days": 25, "band_width": 2.2, "vol_days": 20,
            "vol_percentile": 85, "ibs_exit": 0.75, "max_hold_days": 5, "stop_atr": 2.0,
            "most_traded": 0, "traded_days": 60}


def test_reversal_indicators_match_pandas():
    import random

    rng = random.Random(7)
    rows, price = [], 100.0
    for _ in range(300):
        open_ = price
        price *= 1 + rng.gauss(0, 0.012)
        rows.append((open_, max(open_, price) * (1 + rng.random() * 0.01), min(open_, price) * (1 - rng.random() * 0.01), price))
    table = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    s = SymbolState("AAA", volatility_days=20)
    for number, row in enumerate(rows):
        s.update(f"day {number:03d}", 0, None, *row, 1000)

    last = table.iloc[-1]
    assert s.ibs() == pytest.approx((last.close - last.low) / (last.high - last.low))
    assert s.average_high(10) == pytest.approx(table.high.rolling(10).mean().iloc[-1])
    assert s.average_range(25) == pytest.approx((table.high - table.low).rolling(25).mean().iloc[-1])
    swings = table.close.pct_change().rolling(20).std() * 100
    assert s.volatility(20) == pytest.approx(swings.iloc[-1])
    # "Usual" is judged on completed days only: today's own reading must not be part of it.
    assert s.usual_volatility(85) == pytest.approx(swings.expanding(min_periods=252).quantile(0.85).shift(1).iloc[-1])
    assert s.usual_volatility(85, min_days=290) is None                  # 279 readings so far: not enough history
    assert SymbolState("AAA").usual_volatility(85, min_days=1) is None   # history is kept only on request
    assert SymbolState("AAA").ibs() is None and s.average_high(400) is None and s.volatility(400) is None
    assert s.average_traded_value(60) == pytest.approx(table.close.rolling(60).mean().iloc[-1] * 1000)
    assert s.average_traded_value(400) is None


def _reversal_history(wild_days: int) -> SymbolState:
    """280 quiet days around 100 (daily range 1), the first `wild_days` of them with big daily swings."""
    s = SymbolState("AAA", volatility_days=20)
    for number in range(280):
        swing = 1.5 if number < wild_days else 0.1
        close = 100 + (swing if number % 2 else 0)
        s.update(f"day {number:03d}", 0, None, 100, close + 0.5, close - 0.5, close, 1000)
    return s


def test_reversal_buys_a_close_at_the_days_low_and_sells_the_bounce():
    from bot.strategy.swing_reversal import SwingReversal

    rule = SwingReversal(LONG, REVERSAL)
    s = _reversal_history(wild_days=80)
    assert rule.on_bar(s) is None                                   # an ordinary day
    s.update("drop", 0, None, 100, 100, 97.4, 97.5, 1000)           # closes at the bottom of a 2.5% fall
    signal = rule.on_bar(s)
    assert signal.direction == LONG and signal.max_hold_bars == 5 and signal.target is None
    assert signal.stop == pytest.approx(97.5 - 2.0 * s.atr) and signal.strength == pytest.approx(-0.1 / 2.6)
    assert not rule.should_exit(s)

    s.update("drift", 0, None, 97.5, 99, 97.5, 98.2, 1000)          # mid-range close, below yesterday's high of 100
    assert not rule.should_exit(s)
    s.update("bounce", 0, None, 98.2, 99.4, 98, 99.3, 1000)         # closes above yesterday's high of 99
    assert rule.should_exit(s)

    for o, h, l, c in ((100, 100, 97.4, 99.0), (100, 100, 99.3, 99.4)):
        other = _reversal_history(wild_days=80)
        other.update("drop", 0, None, o, h, l, c, 1000)
        assert rule.on_bar(other) is None                           # closed off the low; too small a fall

    calm = _reversal_history(wild_days=0)                           # same fall, but in a stock that never moved like this
    calm.update("drop", 0, None, 100, 100, 97.4, 97.5, 1000)
    assert calm.volatility(20) > calm.usual_volatility(85) and rule.on_bar(calm) is None
    with pytest.raises(ValueError, match="long only"):
        SwingReversal(SHORT, REVERSAL)

    busiest = SwingReversal(LONG, {**REVERSAL, "most_traded": 2})   # the same fall, in a rule for the 2 busiest stocks
    s = _reversal_history(wild_days=80)
    s.update("drop", 0, None, 100, 100, 97.4, 97.5, 1000)
    assert rule.traded_rank_days == 0 and busiest.traded_rank_days == 60
    assert busiest.on_bar(s) is None                                # not ranked yet
    s.traded_rank = 3
    assert busiest.on_bar(s) is None                                # third busiest: left out
    s.traded_rank = 2
    assert busiest.on_bar(s) is not None


def reversal_config(most_traded=0):
    """Only the snap-back rule, loosened so that made-up prices give it enough trades to check."""
    full = swing_config().model_dump()
    loose = {**REVERSAL, "ibs_entry": 0.3, "band_width": 0.5, "vol_percentile": 95, "most_traded": most_traded}
    full["strategies"] = {"swing_reversal": {"long": {"params": loose}, "bounds": {"ibs_entry": [0.05, 0.3]}}}
    return type(swing_config())(**full)


def test_reversal_trades_in_a_backtest_and_cannot_see_the_future():
    cfg = reversal_config()
    frame = daily_frame(cfg, days=700)
    dates = Replay(frame).dates
    cutoff = dates[600]
    other = daily_frame(cfg, days=700, seed=4)
    altered = pd.concat([frame[frame["date"] < cutoff], other[other["date"] >= cutoff]], ignore_index=True)
    a = run_backtest(cfg, frame, cost_profile="free")
    b = run_backtest(cfg, altered, cost_profile="free")
    before = [d for d in a.decisions if d[0] < cutoff]
    assert len(before) >= 10 and before == [d for d in b.decisions if d[0] < cutoff]
    assert a.decisions != b.decisions
    assert min(d[0] for d in a.decisions) >= dates[272]              # a year of volatility history comes first
    assert {t.exit_reason for t in a.trades} <= {"stop", "rule_exit", "time_exit", "end_of_test"}
    for t in a.trades:
        assert t.direction == LONG and t.strategy == "swing_reversal_long"
        assert dates.index(t.date) - dates.index(str(t.entry_ts.date())) <= REVERSAL["max_hold_days"]


def test_reversal_can_be_limited_to_the_most_traded_stocks():
    whole_list = reversal_config()
    frame = daily_frame(whole_list, days=700)
    everywhere = run_backtest(whole_list, frame, cost_profile="free").decisions
    busiest = run_backtest(reversal_config(most_traded=2), frame, cost_profile="free").decisions

    # Rebuild the ranking by hand: average traded value of the 60 days BEFORE the signal day.
    stocks = frame[frame["symbol"].isin(SYMBOLS)]
    traded = (stocks["close"] * stocks["volume"]).groupby([stocks["date"], stocks["symbol"]]).sum().unstack()
    rank = traded.rolling(60).mean().shift(1).rank(axis=1, ascending=False)
    signals = lambda decisions: {(d[0], d[2]) for d in decisions}
    allowed = {(date, symbol) for date, symbol in signals(everywhere) if rank.loc[date, symbol] <= 2}
    assert signals(busiest) == allowed                               # exactly the signals in the two busiest stocks
    assert 5 <= len(allowed) < len(signals(everywhere))              # and the filter really removed some
    assert len({symbol for _, symbol in allowed}) == 3               # which stocks are busiest changes over time


def test_market_filter_blocks_trades_against_the_market_trend(frame):
    cfg = swing_config()
    unfiltered = run_backtest(cfg, frame, cost_profile="free")
    cfg.settings.market_filter.enabled = True
    cfg.settings.market_filter.trend_days = 50
    filtered = run_backtest(cfg, frame, cost_profile="free")
    blocked = [d for d in filtered.decisions if d[6].startswith("market filter")]
    assert blocked and not any(d[6].startswith("market filter") for d in unfiltered.decisions)
    assert len(filtered.trades) < len(unfiltered.trades)

    # Rebuild the market's 50-day average by hand and check every trade agreed with it at decision time.
    market = frame[frame["symbol"] == MARKET].set_index("date")["close"]
    above = (market > market.rolling(50).mean())
    dates = list(market.index)
    for d in filtered.decisions:
        date, direction, taken, reason = d[0], d[4], d[5], d[6]
        if taken:
            assert above[date] == (direction > 0)
        if reason.startswith("market filter") and "known" not in reason:
            assert above[date] != (direction > 0)
    assert filtered.trades and all(dates.index(str(t.entry_ts.date())) > 0 for t in filtered.trades)


def test_competing_signals_get_slots_strongest_first():
    from bot.engine import Engine
    from bot.memory.journal import NullJournal
    from bot.risk import RiskManager
    from bot.strategy.base import Signal, Strategy

    class Stub(Strategy):
        kind = "stub"
        strengths = {"AAA": 1.0, "BBB": 5.0, "CCC": 3.0}

        def on_bar(self, s):
            return Signal(LONG, s.close * 0.9, None, "stub", strength=self.strengths[s.symbol])

    def first_position(rank: bool) -> list[str]:
        settings = swing_config().settings
        settings.risk.max_open_positions = 1
        costs = settings.costs.profiles["free"]
        broker = SimBroker(10_000, costs)
        engine = Engine(broker, [Stub(LONG, {})], RiskManager(settings.risk, settings.session, costs), NullJournal(),
                        set(SYMBOLS), MARKET, settings.session.flatten_minute, hold_overnight=True, rank_signals=rank)
        for day in ("2024-01-02", "2024-01-03"):
            for symbol in SYMBOLS:  # alphabetical, as in a real replay
                engine.on_bar(symbol, day, 0, day, 100, 101, 99, 100, 1000)
        taken = [d[2] for d in engine.decisions if d[5]]
        assert broker.open_symbols() == taken[:1]
        return taken[:1]

    assert first_position(rank=False) == ["AAA"]   # first come, first served
    assert first_position(rank=True) == ["BBB"]    # the strongest signal wins the only slot


# --- simulated broker --------------------------------------------------------------------
def _order(direction=1, stop=90.0, qty=10):
    return Order(1, "AAA", direction, qty, stop, None, "t", 1, 100.0, None)


def test_requested_exit_fills_at_the_next_open():
    broker = SimBroker(10_000, swing_config().settings.costs.profiles["free"])
    broker.submit(_order())
    broker.on_bar("AAA", None, "2024-01-02", 0, 100, 102, 99, 101)
    broker.request_exit("AAA", "rule_exit")
    assert "AAA" in broker.positions                # still open until the next bar
    trade = broker.on_bar("AAA", None, "2024-01-03", 0, 104, 110, 80, 105)[0][1]
    assert trade.exit_reason == "rule_exit" and trade.exit_ref == 104   # the open, not the stop or the close
    assert trade.net == pytest.approx(40.0) and trade.nights_held == 1


def test_overnight_financing_is_charged_per_night():
    cfg = swing_config()
    broker = SimBroker(10_000, cfg.settings.costs.profiles["cfd"])
    free = SimBroker(10_000, cfg.settings.costs.profiles["free"])
    for b in (broker, free):
        b.submit(_order())
        b.on_bar("AAA", None, "2024-01-05", 0, 100, 101, 99, 100)      # Friday
        b.request_exit("AAA", "rule_exit")
    trade = broker.on_bar("AAA", None, "2024-01-08", 0, 100, 101, 99, 100)[0][1]   # Monday: 3 nights
    assert trade.nights_held == 3
    financing = 7.3 / 100 / 365 * 3 * 10 * trade.entry_price
    assert financing == pytest.approx(0.0002 * 3 * 10 * trade.entry_price)
    at_fills = trade.gross - trade.spread_slippage
    assert trade.fees == pytest.approx(0.005 * abs(at_fills) + financing)
    same_day = SimBroker(10_000, cfg.settings.costs.profiles["cfd"])
    same_day.submit(_order())
    same_day.on_bar("AAA", None, "2024-01-05", 0, 100, 101, 99, 100)
    assert same_day.close("AAA", None, "2024-01-05", "time_exit")[1].nights_held == 0


def test_overnight_gap_through_stop_fills_at_the_open():
    broker = SimBroker(10_000, swing_config().settings.costs.profiles["free"])
    broker.submit(_order(stop=95.0))
    broker.on_bar("AAA", None, "2024-01-02", 0, 100, 101, 99, 100)
    trade = broker.on_bar("AAA", None, "2024-01-03", 0, 90, 91, 89, 90)[0][1]
    assert trade.exit_reason == "stop" and trade.exit_ref == 90 and trade.net == pytest.approx(-100.0)


# --- engine ------------------------------------------------------------------------------
def test_positions_are_held_across_days_and_closed_at_the_end(frame):
    cfg = swing_config()
    result = run_backtest(cfg, frame, cost_profile="free")
    assert len(result.trades) > 30
    assert any(t.nights_held > 0 for t in result.trades)
    assert {t.exit_reason for t in result.trades} <= {"stop", "rule_exit", "time_exit", "end_of_test"}
    assert "rule_exit" in {t.exit_reason for t in result.trades}
    assert result.daily[-1][1] == pytest.approx(10_000 + sum(t.net for t in result.trades))  # nothing left open


def test_holding_time_limit(frame):
    cfg = swing_config()
    dates = Replay(frame).dates
    result = run_backtest(cfg, frame, cost_profile="free")
    pullbacks = [t for t in result.trades if t.strategy.startswith("swing_pullback")]
    assert any(t.exit_reason == "time_exit" for t in pullbacks)
    for t in pullbacks:
        held = dates.index(t.date) - dates.index(str(t.entry_ts.date()))
        assert held <= PULLBACK["max_hold_days"]
        if t.exit_reason == "time_exit":
            assert held == PULLBACK["max_hold_days"]   # in at one open, out at the open four days later


def test_intraday_mode_still_closes_everything_each_day():
    cfg = make_config()
    session = cfg.settings.session
    frame = build_frame(generate([MARKET, *SYMBOLS], 30, 5, session, seed=1), session, MARKET)
    result = run_backtest(cfg, frame, cost_profile="free")
    assert result.trades and all(t.nights_held == 0 for t in result.trades)


def test_swing_no_look_ahead(frame):
    cfg = swing_config()
    dates = Replay(frame).dates
    cutoff = dates[300]
    other = daily_frame(cfg, seed=4)
    altered = pd.concat([frame[frame["date"] < cutoff], other[other["date"] >= cutoff]], ignore_index=True)
    a = run_backtest(cfg, frame, cost_profile="free")
    b = run_backtest(cfg, altered, cost_profile="free")
    before = [d for d in a.decisions if d[0] < cutoff]
    assert len(before) > 30 and before == [d for d in b.decisions if d[0] < cutoff]
    closed = lambda r: [t for t in r.trades if t.date < cutoff]
    assert closed(a) == closed(b) and a.decisions != b.decisions


def test_swing_tuning_runs_and_cannot_see_the_future(frame):
    cfg = swing_config()
    t = cfg.settings.tuning
    t.train_days, t.validate_days, t.step_days, t.trials = 150, 60, 60, 4
    t.min_train_trades, t.min_validate_trades = 3, 1
    unit = Unit("swing_pullback", "long")
    dates = Replay(frame).dates
    other = daily_frame(cfg, seed=4)
    altered = pd.concat([frame[frame["date"] < dates[300]], other[other["date"] >= dates[300]]], ignore_index=True)
    a = tune_step(cfg, Replay(frame), unit, dict(PULLBACK), as_of=300, profile="free")
    b = tune_step(cfg, Replay(altered), unit, dict(PULLBACK), as_of=300, profile="free")
    assert (a.after, a.adopted, a.active, a.train_best) == (b.after, b.adopted, b.active, b.train_best)
    study = walk_forward(cfg, frame, profiles=["free"], workers=1)
    assert study.dates == dates[210:]
    assert len(study.chains) == 4


# --- metrics and config ------------------------------------------------------------------
def test_drawdown_counts_open_positions():
    goal = swing_config().settings.goal
    dates = ["2024-01-02", "2024-01-03", "2024-01-04"]
    daily = [("2024-01-02", 10_000), ("2024-01-03", 8_000), ("2024-01-04", 10_100)]   # fell 20% while open
    m = compute_metrics([], dates, 10_000, goal, daily)
    assert m["max_drawdown_pct"] == pytest.approx(20.0)
    assert compute_metrics([], dates, 10_000, goal)["max_drawdown_pct"] == 0


def test_merge_overrides_only_what_is_listed():
    base = {"data": {"feed": "iex", "bar_minutes": 5}, "risk": {"max_open_positions": 3}, "mode": "backtest"}
    out = merge(base, {"data": {"feed": "sip"}, "risk": {"max_open_positions": 6}})
    assert out == {"data": {"feed": "sip", "bar_minutes": 5}, "risk": {"max_open_positions": 6}, "mode": "backtest"}
    assert base["data"]["feed"] == "iex"


def test_load_named_system(tmp_path):
    (tmp_path / "config" / "swing").mkdir(parents=True)
    base = make_config()
    import yaml
    (tmp_path / "config" / "settings.yaml").write_text(yaml.safe_dump(base.settings.model_dump()))
    (tmp_path / "config" / "strategies.yaml").write_text(yaml.safe_dump({k: v.model_dump() for k, v in base.strategies.items()}))
    (tmp_path / "config" / "swing" / "settings.yaml").write_text("session:\n  hold_overnight: true\n  entry_start_minute: 0\n")
    (tmp_path / "config" / "swing" / "strategies.yaml").write_text(
        yaml.safe_dump({"swing_breakout": {"long": {"params": BREAKOUT}}}))
    swing = load_config(tmp_path, "swing")
    assert swing.settings.session.hold_overnight and list(swing.strategies) == ["swing_breakout"]
    assert swing.settings.costs == base.settings.costs
    assert not load_config(tmp_path).settings.session.hold_overnight
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path, "nope")
