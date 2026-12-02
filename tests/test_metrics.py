import pytest

from bot.config import Goal
from bot.learning.metrics import compute_metrics
from tests.conftest import make_trade

DATES = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]


def test_drawdown_and_totals():
    trades = [
        make_trade(500, DATES[0], "1"), make_trade(-1050, DATES[1], "2"),
        make_trade(300, DATES[2], "3"), make_trade(400, DATES[3], "4"),
    ]
    m = compute_metrics(trades, DATES, 10_000, Goal(max_drawdown_pct=20, min_trades=2))
    assert m["trades"] == 4 and m["net"] == pytest.approx(150)
    assert m["win_rate_pct"] == pytest.approx(75)
    assert m["max_drawdown_pct"] == pytest.approx(10.0)  # 10,500 -> 9,450
    assert m["profit_factor"] == pytest.approx(1200 / 1050)
    assert m["goal_met"] and m["score"] == m["sharpe"] > 0


def test_broken_goal_zeroes_a_positive_score():
    trades = [make_trade(500, DATES[0], "1"), make_trade(-1050, DATES[1], "2"), make_trade(900, DATES[2], "3")]
    too_deep = compute_metrics(trades, DATES, 10_000, Goal(max_drawdown_pct=5, min_trades=2))
    assert too_deep["sharpe"] > 0 and too_deep["score"] == 0 and not too_deep["goal_met"]
    too_few = compute_metrics(trades, DATES, 10_000, Goal(max_drawdown_pct=50, min_trades=100))
    assert too_few["score"] == 0 and "fewer" in too_few["goal_broken"][0]


def test_losing_result_keeps_its_negative_score():
    trades = [make_trade(-100, DATES[0], "1"), make_trade(-300, DATES[1], "2"), make_trade(50, DATES[2], "3")]
    m = compute_metrics(trades, DATES, 10_000, Goal(max_drawdown_pct=1, min_trades=100))
    assert m["score"] < 0


def test_no_trades():
    m = compute_metrics([], DATES, 10_000, Goal(max_drawdown_pct=10, min_trades=1))
    assert m["trades"] == 0 and m["score"] == 0 and m["max_drawdown_pct"] == 0
