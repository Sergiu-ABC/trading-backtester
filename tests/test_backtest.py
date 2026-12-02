import json

import pandas as pd

from bot.backtest import run_backtest
from bot.memory.journal import Journal
from tests.conftest import make_config, make_frame


def test_no_look_ahead(cfg, frame):
    """Changing the future must not change any earlier decision or trade."""
    dates = sorted(frame["date"].unique())
    cutoff = dates[20]
    other = make_frame(cfg, seed=2)
    altered = pd.concat([frame[frame["date"] < cutoff], other[other["date"] >= cutoff]], ignore_index=True)

    original = run_backtest(cfg, frame, cost_profile="free")
    changed = run_backtest(cfg, altered, cost_profile="free")

    before = [d for d in original.decisions if d[0] < cutoff]
    assert len(before) > 20, "the test needs a meaningful number of decisions"
    assert before == [d for d in changed.decisions if d[0] < cutoff]
    assert [t for t in original.trades if t.date < cutoff] == [t for t in changed.trades if t.date < cutoff]
    assert original.decisions != changed.decisions  # the future really was different


def test_doing_nothing_scores_zero(cfg, frame):
    for strategy in cfg.strategies.values():
        strategy.enabled = False
    result = run_backtest(cfg, frame)
    assert result.metrics["trades"] == 0 and result.metrics["net"] == 0 and result.metrics["score"] == 0
    assert all(equity == 10_000 for _, equity in result.daily)


def test_higher_costs_give_lower_results(cfg, frame):
    free = run_backtest(cfg, frame, cost_profile="free")
    shares = run_backtest(cfg, frame, cost_profile="shares")
    assert free.metrics["trades"] > 0
    assert free.metrics["costs"] == 0
    assert shares.metrics["costs"] > 0
    assert shares.metrics["net"] < free.metrics["net"]


def test_side_switch_limits_direction(cfg, frame):
    long_only = run_backtest(cfg, frame, side="long", cost_profile="free")
    short_only = run_backtest(cfg, frame, side="short", cost_profile="free")
    assert long_only.trades and all(t.direction == 1 for t in long_only.trades)
    assert short_only.trades and all(t.direction == -1 for t in short_only.trades)


def test_nothing_is_held_overnight_and_limits_hold(cfg, frame):
    result = run_backtest(cfg, frame, cost_profile="free")
    session = cfg.settings.session
    per_day: dict[str, int] = {}
    for t in result.trades:
        assert t.entry_ts.date() == t.exit_ts.date()
        assert session.entry_start_minute < t.entry_minute <= session.entry_end_minute + cfg.settings.data.bar_minutes
        per_day[t.date] = per_day.get(t.date, 0) + 1
    assert max(per_day.values()) <= cfg.settings.risk.max_trades_per_day
    assert result.daily[-1][1] == 10_000 + sum(t.net for t in result.trades)


def test_journal_records_decisions_orders_and_trades(cfg, frame, tmp_path):
    journal = Journal(tmp_path / "bot.db")
    result = run_backtest(cfg, frame, journal=journal, label="test run")
    db = journal.db
    count = lambda table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    assert count("decisions") == len(result.decisions)
    assert count("trades") == len(result.trades)
    assert count("orders") == sum(1 for d in result.decisions if d[5])
    assert count("equity") == len(result.dates)
    assert count("param_versions") == 1
    skipped = db.execute("SELECT skip_reason, features_json FROM decisions WHERE taken = 0 LIMIT 1").fetchone()
    assert skipped is None or skipped["skip_reason"]
    features = json.loads(db.execute("SELECT features_json FROM decisions LIMIT 1").fetchone()[0])
    assert {"minute", "rvol", "vwap_dist_sigma", "market_change_pct"} <= set(features)
    run = db.execute("SELECT metrics_json, param_version_id FROM runs").fetchone()
    assert json.loads(run["metrics_json"])["trades"] == len(result.trades)

    run_backtest(cfg, frame, journal=journal, label="same rules again")
    assert count("param_versions") == 1  # identical rules are stored once
    journal.close()
