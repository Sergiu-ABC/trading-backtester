import pytest

from bot.broker.base import Order
from bot.broker.sim import SimBroker
from tests.conftest import make_config

D = "2024-01-02"


def _broker(profile: str = "free") -> SimBroker:
    return SimBroker(10_000, make_config().settings.costs.profiles[profile])


def _order(direction: int, stop: float, target: float | None, qty: float = 10) -> Order:
    return Order(id=1, symbol="AAA", direction=direction, qty=qty, stop=stop, target=target,
                 strategy="test", decision_id=1, ref_price=100, ts=None)


def test_long_trade_charges_every_cost():
    broker = _broker("shares")  # 1 bps half-spread, 1 bps slippage, 15 bps currency fee each way
    broker.submit(_order(1, stop=95, target=110))
    events = broker.on_bar("AAA", None, D, 5, 100, 101, 99.5, 100.5)
    assert events[0][0] == "entry"
    assert events[0][1].entry_price == pytest.approx(100 * 1.0002)
    trade = broker.on_bar("AAA", None, D, 10, 100.5, 111, 100, 110.5)[0][1]
    assert trade.exit_reason == "target"
    assert trade.gross == pytest.approx(100.0)
    exit_fill = 110 * (1 - 0.0001)
    at_fills = 10 * (exit_fill - 100.02)
    fees = 0.0015 * 10 * (100.02 + exit_fill)
    assert trade.spread_slippage == pytest.approx(100.0 - at_fills)
    assert trade.fees == pytest.approx(fees)
    assert trade.net == pytest.approx(at_fills - fees)
    assert broker.equity() == pytest.approx(10_000 + trade.net)


def test_short_profits_when_price_falls_and_loses_when_it_rises():
    broker = _broker()
    broker.submit(_order(-1, stop=105, target=90))
    broker.on_bar("AAA", None, D, 5, 100, 100.5, 99, 99.5)
    assert broker.equity() == pytest.approx(10_000 + 10 * (100 - 99.5))  # open profit on a short
    trade = broker.on_bar("AAA", None, D, 10, 99.5, 100, 89, 90)[0][1]
    assert trade.exit_reason == "target" and trade.net == pytest.approx(100.0)

    broker.submit(_order(-1, stop=105, target=90))
    broker.on_bar("AAA", None, D, 15, 100, 101, 99.5, 100.5)
    trade = broker.on_bar("AAA", None, D, 20, 100.5, 106, 100, 105.5)[0][1]
    assert trade.exit_reason == "stop" and trade.net == pytest.approx(-50.0)
    assert trade.r_multiple == pytest.approx(-1.0)


def test_cfd_fee_is_a_share_of_the_result():
    broker = _broker("cfd")
    broker.submit(_order(1, stop=95, target=110))
    broker.on_bar("AAA", None, D, 5, 100, 101, 99.5, 100.5)
    trade = broker.on_bar("AAA", None, D, 10, 100.5, 111, 100, 110.5)[0][1]
    at_fills = trade.gross - trade.spread_slippage
    assert trade.fees == pytest.approx(0.005 * at_fills)


def test_stop_wins_when_one_bar_touches_stop_and_target():
    broker = _broker()
    broker.submit(_order(1, stop=95, target=110))
    broker.on_bar("AAA", None, D, 5, 100, 101, 99.5, 100.5)
    trade = broker.on_bar("AAA", None, D, 10, 100.5, 111, 94, 100)[0][1]
    assert trade.exit_reason == "stop" and trade.exit_ref == 95


def test_gap_through_stop_fills_at_the_open():
    broker = _broker()
    broker.submit(_order(1, stop=95, target=110))
    broker.on_bar("AAA", None, D, 5, 100, 101, 99.5, 100.5)
    trade = broker.on_bar("AAA", None, D, 10, 93, 94, 92, 93.5)[0][1]
    assert trade.exit_ref == 93 and trade.net == pytest.approx(-70.0)


def test_entry_cancelled_when_open_is_beyond_the_stop():
    broker = _broker()
    broker.submit(_order(1, stop=95, target=110))
    events = broker.on_bar("AAA", None, D, 5, 94, 96, 93, 95)
    assert events[0][0] == "cancel" and not broker.positions and not broker.pending


def test_time_exit_closes_at_last_price():
    broker = _broker()
    broker.submit(_order(1, stop=95, target=110))
    broker.on_bar("AAA", None, D, 5, 100, 102, 99.5, 101)
    trade = broker.close("AAA", None, D, "time_exit")[1]
    assert trade.exit_reason == "time_exit" and trade.net == pytest.approx(10.0)
    assert broker.open_count() == 0
