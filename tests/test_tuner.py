import pandas as pd
import pytest

from bot.backtest import Replay, run_backtest
from bot.learning.tuner import (
    Unit, configure, enabled_units, fold_starts, search_space, should_adopt, tune_step, walk_forward,
)
from tests.conftest import make_config, make_frame

ORB_LONG = Unit("orb", "long")


def _small(cfg):
    """Tuning windows small enough for a fast test."""
    t = cfg.settings.tuning
    t.train_days, t.validate_days, t.step_days, t.trials = 12, 6, 6, 4
    t.min_train_trades, t.min_validate_trades = 3, 1
    return cfg


def test_search_space_stays_in_bounds_and_within_reach(cfg):
    current = dict(cfg.strategies["orb"].long.params)
    space = search_space(cfg, ORB_LONG, current, max_step_pct=25)
    assert set(space) == set(current)
    for name, values in space.items():
        low, high = cfg.strategies["orb"].bounds[name]
        assert all(low <= v <= high for v in values)
        assert current[name] in values
        assert max(abs(v - current[name]) for v in values) <= (high - low) * 0.25 + 1e-9
    assert space["range_minutes"] == [5, 10, 15, 20, 25]  # 15 +/- 2 steps of 5 (25% of the 5-60 range, rounded down)
    assert space["target_r"][0] == 1.25 and space["target_r"][-1] == 2.75


def test_search_space_ignores_parameters_without_bounds(cfg):
    del cfg.strategies["orb"].bounds["min_rvol"]
    assert "min_rvol" not in search_space(cfg, ORB_LONG, dict(cfg.strategies["orb"].long.params), 25)


def test_gate_refuses_a_candidate_that_is_not_better_on_unseen_days():
    assert not should_adopt(1.0, 0.5, 0.5)       # worse
    assert not should_adopt(1.0, 1.2, 0.5)       # better, but not by the required margin
    assert should_adopt(1.0, 1.6, 0.5)
    assert not should_adopt(1.0, None, 0.5)      # too few trades to judge
    assert not should_adopt(None, 0.3, 0.5)      # nothing to compare with: must clear the margin from zero
    assert should_adopt(None, 0.6, 0.5)
    assert should_adopt(-4.0, -3.0, 0.5)


def test_configure_trades_only_the_assigned_units(cfg, frame):
    solo = configure(cfg, {ORB_LONG: dict(cfg.strategies["orb"].long.params)})
    result = run_backtest(solo, frame, cost_profile="free")
    assert result.trades and {t.strategy for t in result.trades} == {"orb_long"}
    assert len(enabled_units(solo)) == 1 and len(enabled_units(cfg)) == 4


def test_window_only_trades_inside_it(cfg, frame):
    replay = Replay(frame)
    result = run_backtest(cfg, replay, cost_profile="free", first=12, last=20)
    assert result.dates == replay.dates[12:20]
    assert result.trades and all(replay.dates[12] <= t.date < replay.dates[20] for t in result.trades)
    assert all(d[0] >= replay.dates[12] for d in result.decisions)


def test_tune_step_respects_step_limit_and_keeps_rules_when_not_adopted(cfg, frame):
    _small(cfg)
    replay = Replay(frame)
    current = dict(cfg.strategies["orb"].long.params)
    step = tune_step(cfg, replay, ORB_LONG, current, as_of=24, profile="free")
    assert step.before == current
    space = search_space(cfg, ORB_LONG, current, cfg.settings.tuning.max_step_pct)
    assert all(step.after[name] in values for name, values in space.items())
    if not step.adopted:
        assert step.after == current
    else:
        assert step.validate_candidate >= (step.validate_current or 0) + cfg.settings.tuning.min_improvement


def test_tuner_cannot_see_the_future(cfg, frame):
    _small(cfg)
    dates = sorted(frame["date"].unique())
    other = make_frame(cfg, seed=2)
    altered = pd.concat([frame[frame["date"] < dates[24]], other[other["date"] >= dates[24]]], ignore_index=True)
    current = dict(cfg.strategies["orb"].long.params)
    a = tune_step(cfg, Replay(frame), ORB_LONG, current, as_of=24, profile="free")
    b = tune_step(cfg, Replay(altered), ORB_LONG, current, as_of=24, profile="free")
    assert (a.after, a.adopted, a.active, a.train_best, a.validate_current) == (
        b.after, b.adopted, b.active, b.train_best, b.validate_current)


def test_walk_forward_trades_only_the_unseen_period(cfg, frame):
    _small(cfg)
    replay = Replay(frame)
    starts = fold_starts(cfg, len(replay.dates))
    assert starts == [18, 24]
    study = walk_forward(cfg, frame, profiles=["free"], workers=1)
    assert study.dates == replay.dates[18:]
    results = study.variants["free"]
    assert set(results) == {"original", "tuned", "benched"}
    for result in results.values():
        assert result.dates == study.dates
        assert all(t.date >= replay.dates[18] for t in result.trades)
    assert len(study.chains) == 4 and all(len(steps) == 2 for steps in study.chains.values())
    for steps in study.chains.values():
        assert steps[1].before == steps[0].after  # each re-tune starts from the last outcome
    # The untouched rules, traded fold by fold, match one plain backtest of the same days.
    plain = run_backtest(cfg, replay, cost_profile="free", first=18)
    assert results["original"].metrics["net"] == pytest.approx(plain.metrics["net"])


def test_not_enough_data_is_reported(cfg, frame):
    with pytest.raises(ValueError):
        walk_forward(cfg, frame, profiles=["free"], workers=1)  # default windows need 160 days; the frame has 30
