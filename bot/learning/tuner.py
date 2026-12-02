"""Walk-forward re-tuning.

At each re-tune date the tuner looks only at earlier days:
  1. SEARCH   parameter sets near the current ones on the training window.
  2. CHECK    the best one against the current set on later days the search never saw.
  3. ADOPT    it only if it wins that check by a margin. Otherwise nothing changes.
The following days are then traded with whatever is in force. Stitching those following
days together shows what re-tuning would really have achieved, without hindsight.

Each strategy side (for example "orb long") is tuned on its own.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable

import optuna
import pandas as pd

from bot.backtest import BacktestResult, Replay, replay_window, run_backtest, strategy_params
from bot.config import Config
from bot.learning.metrics import compute_metrics
from bot.memory.journal import NullJournal
from bot.strategy.base import strategy_class

optuna.logging.set_verbosity(optuna.logging.WARNING)

DISQUALIFIED = -100.0  # what the search is told about a parameter set with too few trades
VARIANTS = ("original", "tuned", "benched")


@dataclass(frozen=True)
class Unit:
    """One strategy trading one direction."""

    kind: str
    side: str  # long | short

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.side}"


@dataclass
class Step:
    """What happened at one re-tune date for one unit."""

    as_of: str  # first day traded with the outcome of this step
    before: dict
    after: dict
    adopted: bool
    active: bool  # False = the rules in force lost on the unseen check days
    train_current: float | None
    train_best: float | None
    validate_current: float | None
    validate_candidate: float | None


@dataclass
class Study:
    dates: list[str]  # the unseen period every variant was traded on
    chains: dict[tuple[str, Unit], list[Step]]  # (cost profile, unit) -> steps
    variants: dict[str, dict[str, BacktestResult]]  # cost profile -> variant -> result


def enabled_units(cfg: Config) -> list[Unit]:
    return [
        Unit(kind, side)
        for kind, strategy in cfg.strategies.items()
        if strategy.enabled
        for side in ("long", "short")
        if getattr(strategy, side) is not None and getattr(strategy, side).enabled
    ]


def configure(cfg: Config, assignment: dict[Unit, dict | None]) -> Config:
    """A copy of the config that trades only the given units, with the given parameters.
    A unit mapped to None, or missing, is switched off."""
    out = cfg.model_copy(deep=True)
    for kind, strategy in out.strategies.items():
        for side in ("long", "short"):
            side_cfg = getattr(strategy, side)
            if side_cfg is None:
                continue
            params = assignment.get(Unit(kind, side))
            side_cfg.enabled = params is not None
            if params is not None:
                side_cfg.params = dict(params)
    return out


def search_space(cfg: Config, unit: Unit, current: dict, max_step_pct: float) -> dict[str, list[float]]:
    """Grid values each parameter may take at this re-tune: inside its bounds and no further
    from the current value than `max_step_pct` of the bound range."""
    steps = strategy_class(unit.kind).steps
    bounds = cfg.strategies[unit.kind].bounds
    space: dict[str, list[float]] = {}
    for name, value in current.items():
        if name not in bounds or name not in steps:
            continue
        low, high = bounds[name]
        step = steps[name]
        count = round((high - low) / step)
        position = min(max(round((value - low) / step), 0), count)
        reach = max(1, int(count * max_step_pct / 100))  # rounded down; never less than one grid step
        space[name] = [round(low + i * step, 6) for i in range(max(0, position - reach), min(count, position + reach) + 1)]
    return space


def should_adopt(validate_current: float | None, validate_candidate: float | None, min_improvement: float) -> bool:
    """The gate: a candidate is adopted only if it beats the current rules on unseen days."""
    if validate_candidate is None:
        return False
    return validate_candidate >= (validate_current or 0.0) + min_improvement


def tune_step(cfg: Config, replay: Replay, unit: Unit, current: dict, as_of: int, profile: str, seed: int = 0) -> Step:
    """One re-tune for one unit, using only days before index `as_of`."""
    tuning = cfg.settings.tuning
    validate_from = as_of - tuning.validate_days
    train_from = validate_from - tuning.train_days
    base = cfg.model_copy(deep=True)
    base.settings.goal.min_trades = 1  # windows are short; trade minimums are applied here instead

    def score(params: dict, first: int, last: int, min_trades: int) -> float | None:
        metrics = run_backtest(configure(base, {unit: params}), replay, first=first, last=last, cost_profile=profile).metrics
        return metrics["score"] if metrics["trades"] >= min_trades else None

    train_current = score(current, train_from, validate_from, tuning.min_train_trades)
    space = search_space(cfg, unit, current, tuning.max_step_pct)
    tried: dict[tuple, tuple[float | None, dict]] = {}

    def objective(trial: optuna.Trial) -> float:
        params = dict(current)
        for name, values in space.items():
            params[name] = values[trial.suggest_int(name, 0, len(values) - 1)]
        key = tuple(sorted(params.items()))
        if key not in tried:
            tried[key] = (score(params, train_from, validate_from, tuning.min_train_trades), params)
        result = tried[key][0]
        return DISQUALIFIED if result is None else result

    if space:
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=tuning.trials)
    qualified = [(result, params) for result, params in tried.values() if result is not None]
    train_best, candidate = max(qualified, key=lambda item: item[0], default=(None, None))
    if candidate is not None and train_current is not None and train_best <= train_current:
        candidate = None  # the search found nothing better than what is already in force

    validate_current = score(current, validate_from, as_of, tuning.min_validate_trades)
    validate_candidate, adopted = None, False
    if candidate is not None and candidate != current:
        validate_candidate = score(candidate, validate_from, as_of, tuning.min_validate_trades)
        adopted = should_adopt(validate_current, validate_candidate, tuning.min_improvement)
    in_force = validate_candidate if adopted else validate_current
    return Step(
        as_of=replay.dates[as_of] if as_of < len(replay.dates) else "next session",
        before=dict(current),
        after=dict(candidate) if adopted else dict(current),
        adopted=adopted,
        active=(in_force or 0.0) > 0,
        train_current=train_current,
        train_best=train_best,
        validate_current=validate_current,
        validate_candidate=validate_candidate,
    )


def fold_starts(cfg: Config, days: int) -> list[int]:
    """Day indexes at which a re-tune happens. Everything from the first one on is unseen."""
    tuning = cfg.settings.tuning
    return list(range(tuning.train_days + tuning.validate_days, days, tuning.step_days))


def run_chain(cfg: Config, replay: Replay, unit: Unit, profile: str) -> list[Step]:
    """Re-tune one unit at every fold, each step starting from the previous step's outcome."""
    params = dict(getattr(cfg.strategies[unit.kind], unit.side).params)
    steps = []
    for number, as_of in enumerate(fold_starts(cfg, len(replay.dates))):
        step = tune_step(cfg, replay, unit, params, as_of, profile, seed=number)
        steps.append(step)
        params = step.after
    return steps


_worker: dict = {}


def _init_worker(cfg: Config, frame: pd.DataFrame) -> None:
    _worker["cfg"] = cfg
    _worker["replay"] = Replay(frame)


def _chain_task(unit: Unit, profile: str) -> tuple[Unit, str, list[Step]]:
    return unit, profile, run_chain(_worker["cfg"], _worker["replay"], unit, profile)


def evaluate(
    cfg: Config,
    replay: Replay,
    profile: str,
    starts: list[int],
    assignments: list[dict[Unit, dict | None]],
    journal: NullJournal,
    label: str,
) -> BacktestResult:
    """Trade the unseen period fold by fold, each fold with the rules that were in force then."""
    settings = cfg.settings
    equity = settings.account.starting_equity
    trades, daily, decisions = [], [], []
    journal.start_run("walkforward", label, profile, settings.model_dump_json(), strategy_params(cfg))
    for number, first in enumerate(starts):
        last = starts[number + 1] if number + 1 < len(starts) else len(replay.dates)
        fold_cfg = configure(cfg, assignments[number])
        journal.use_params(strategy_params(fold_cfg), source="tuner",
                           reason=f"walk-forward study ({label}), in force from {replay.dates[first]}")
        engine = replay_window(fold_cfg, replay, first=first, last=last, cost_profile=profile,
                               journal=journal, starting_equity=equity)
        trades += engine.trades
        daily += engine.daily
        decisions += engine.decisions
        equity = engine.broker.equity()
    dates = [date for date, _ in daily]
    metrics = compute_metrics(trades, dates, settings.account.starting_equity, settings.goal, daily)
    journal.finish_run(metrics)
    return BacktestResult(label, "both", profile, trades, dates, daily, decisions, metrics)


def walk_forward(
    cfg: Config,
    frame: pd.DataFrame,
    *,
    profiles: list[str] | None = None,
    workers: int = 1,
    journal: NullJournal | None = None,
    progress: Callable[[str], None] | None = None,
) -> Study:
    """Run the whole study: re-tune every unit at every fold, then trade the unseen period
    three ways: original rules, re-tuned rules, and re-tuned with losing sides switched off."""
    journal = journal or NullJournal()
    say = progress or (lambda message: None)
    profiles = profiles or list(cfg.settings.costs.profiles)
    units = enabled_units(cfg)
    replay = Replay(frame)
    starts = fold_starts(cfg, len(replay.dates))
    if not starts:
        raise ValueError("not enough days of data for tuning.train_days + tuning.validate_days")

    jobs = [(unit, profile) for profile in profiles for unit in units]
    chains: dict[tuple[str, Unit], list[Step]] = {}
    if workers <= 1:
        for unit, profile in jobs:
            chains[(profile, unit)] = run_chain(cfg, replay, unit, profile)
            say(f"tuned {unit.name} under {profile} costs ({len(chains)}/{len(jobs)})")
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg, frame)) as pool:
            for future in as_completed([pool.submit(_chain_task, unit, profile) for unit, profile in jobs]):
                unit, profile, steps = future.result()
                chains[(profile, unit)] = steps
                say(f"tuned {unit.name} under {profile} costs ({len(chains)}/{len(jobs)})")

    original = {unit: dict(getattr(cfg.strategies[unit.kind], unit.side).params) for unit in units}
    variants: dict[str, dict[str, BacktestResult]] = {}
    for profile in profiles:
        folds = range(len(starts))
        plans = {
            "original": [original for _ in folds],
            "tuned": [{unit: chains[(profile, unit)][f].after for unit in units} for f in folds],
            "benched": [
                {unit: chains[(profile, unit)][f].after if chains[(profile, unit)][f].active else None for unit in units}
                for f in folds
            ],
        }
        variants[profile] = {
            name: evaluate(cfg, replay, profile, starts, plans[name], journal, f"{name} / {profile}") for name in VARIANTS
        }
        say(f"traded the unseen period under {profile} costs")
    return Study(dates=variants[profiles[0]]["original"].dates, chains=chains, variants=variants)
