from bot.broker.base import Order
from bot.broker.sim import SimBroker
from bot.risk import RiskManager
from bot.strategy.base import LONG, SHORT, Signal
from bot.strategy.indicators import SymbolState
from tests.conftest import make_config, make_trade


def _setup(profile: str = "free", minute: int = 30, kill_file=None, **risk):
    settings = make_config(**risk).settings
    costs = settings.costs.profiles[profile]
    broker = SimBroker(10_000, costs)
    manager = RiskManager(settings.risk, settings.session, costs, kill_file)
    manager.start_day(broker.equity())
    state = SymbolState("AAA")
    state.update("2024-01-02", minute, None, 100, 100, 100, 100, 1000)
    return manager, broker, state


def test_size_risks_the_configured_share_of_the_account():
    manager, broker, state = _setup()
    verdict = manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker)
    assert verdict.ok and verdict.qty == 50  # $50 risk / $1 per share


def test_short_is_sized_the_same_way():
    manager, broker, state = _setup()
    verdict = manager.evaluate(Signal(SHORT, 101.0, 98.0, ""), state, broker)
    assert verdict.ok and verdict.qty == 50


def test_position_size_cap():
    manager, broker, state = _setup()
    verdict = manager.evaluate(Signal(LONG, 99.75, 102.0, ""), state, broker)  # would be 200 shares
    assert verdict.qty == 50  # capped at 50% of the account


def test_leverage_cap_uses_the_lower_of_user_and_broker_limit():
    manager, broker, state = _setup(profile="cfd", max_leverage=0.3, max_position_pct=100)
    assert manager.evaluate(Signal(LONG, 99.75, 102.0, ""), state, broker).qty == 30
    manager, broker, state = _setup(profile="cfd", max_leverage=20, max_position_pct=1000)
    assert manager.evaluate(Signal(LONG, 99.9, 102.0, ""), state, broker).qty == 500  # broker cap 5x


def test_exposure_already_held_counts_against_leverage():
    manager, broker, state = _setup(max_position_pct=100)
    broker.submit(Order(1, "BBB", 1, 80, 99, None, "t", 1, 100.0, None))  # $8,000 waiting to fill
    assert manager.evaluate(Signal(LONG, 99.75, 102.0, ""), state, broker).qty == 20


def test_side_switches():
    manager, broker, state = _setup(allow_short=False)
    assert manager.evaluate(Signal(SHORT, 101.0, 98.0, ""), state, broker).reason == "short trades are switched off"
    manager, broker, state = _setup(allow_long=False)
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "long trades are switched off"


def test_entry_window():
    manager, broker, state = _setup(minute=0)
    assert not manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).ok
    manager, broker, state = _setup(minute=350)
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "outside the entry window"


def test_daily_loss_limit_blocks_new_trades():
    manager, broker, state = _setup()
    broker.realised = -250  # 2.5% down on the day, limit is 2%
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "daily loss limit reached"


def test_consecutive_losses_block_until_next_day():
    manager, broker, state = _setup()
    for _ in range(3):
        manager.on_trade_closed(make_trade(-10))
    assert not manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).ok
    manager.start_day(broker.equity())
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).ok


def test_trade_count_and_open_position_limits():
    manager, broker, state = _setup(max_trades_per_day=1)
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).ok
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "daily trade limit reached"
    manager, broker, state = _setup(max_open_positions=1)
    broker.submit(Order(1, "BBB", 1, 1, 99, None, "t", 1, 100.0, None))
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "maximum open positions reached"


def test_stop_on_wrong_side_is_refused():
    manager, broker, state = _setup()
    assert not manager.evaluate(Signal(LONG, 101.0, 102.0, ""), state, broker).ok
    assert not manager.evaluate(Signal(SHORT, 99.0, 98.0, ""), state, broker).ok


def test_kill_switch(tmp_path):
    kill = tmp_path / "STOP"
    manager, broker, state = _setup(kill_file=kill)
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).ok
    kill.write_text("stopped")
    assert manager.evaluate(Signal(LONG, 99.0, 102.0, ""), state, broker).reason == "kill switch is on"
