"""Is a good backtest skill or luck?

Two questions, both answered as a probability:
- Probabilistic Sharpe: judging ONE test alone, how likely is the true result above zero?
- Deflated Sharpe: after trying MANY variants and keeping the best, how likely is that best
  one above what pure luck would have produced? (Bailey and Lopez de Prado, 2014)

All Sharpe ratios here are per period (per day) unless a name says "annual".
"""
from __future__ import annotations

from math import e, sqrt
from statistics import NormalDist, fmean, pstdev, stdev

from bot.config import Config

EULER = 0.5772156649
TRADING_DAYS = 252
_normal = NormalDist()


def daily_returns(start_equity: float, daily: list[tuple[str, float]]) -> list[float]:
    curve = [equity for _, equity in daily]
    return [(b - a) / a if a > 0 else 0.0 for a, b in zip([start_equity, *curve], curve)]


def probabilistic_sharpe(returns: list[float], threshold: float = 0.0) -> float | None:
    """Probability that the true per-period Sharpe is above `threshold`, allowing for how
    lopsided (skew) and how jumpy (kurtosis) the returns are. None if it cannot be judged."""
    count = len(returns)
    spread = pstdev(returns) if count > 2 else 0.0
    if spread == 0:
        return None
    mean = fmean(returns)
    sharpe = mean / spread
    skew = fmean((r - mean) ** 3 for r in returns) / spread**3
    kurtosis = fmean((r - mean) ** 4 for r in returns) / spread**4
    noise = sqrt(max(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2, 1e-12))
    return _normal.cdf((sharpe - threshold) * sqrt(count - 1) / noise)


def expected_best_by_luck(trials: int, sharpe_spread: float) -> float:
    """The Sharpe the best of `trials` skill-less variants is expected to show, when
    skill-less Sharpes scatter with standard deviation `sharpe_spread`."""
    if trials < 2 or sharpe_spread <= 0:
        return 0.0
    return sharpe_spread * ((1 - EULER) * _normal.inv_cdf(1 - 1 / trials) + EULER * _normal.inv_cdf(1 - 1 / (trials * e)))


def deflated_sharpe(returns: list[float], trials: int, sharpe_spread: float) -> tuple[float | None, float]:
    """(probability the result beats the luck threshold, that threshold). Per-period units."""
    threshold = expected_best_by_luck(trials, sharpe_spread)
    return probabilistic_sharpe(returns, threshold), threshold


def luck_report(results: list[tuple[str, list[float]]]) -> dict:
    """`results` is every variant tried as (name, daily returns). Returns the verdict on the best.

    Two luck thresholds are given, because they answer slightly different doubts:
    - "strict" scatters the skill-less Sharpes as widely as the tried variants actually differ.
      That overstates luck when variants differ for real reasons (for example long versus short).
    - "noise" scatters them only as much as a Sharpe measured over this many days wobbles by chance.
    """
    rows = []
    for name, returns in results:
        spread = pstdev(returns) if len(returns) > 2 else 0.0
        rows.append((name, returns, fmean(returns) / spread if spread > 0 else 0.0))
    rows.sort(key=lambda row: row[2], reverse=True)
    best_name, best_returns, best_sharpe = rows[0]
    sharpes = [row[2] for row in rows]
    trials, days = len(rows), len(best_returns)
    strict, strict_threshold = deflated_sharpe(best_returns, trials, stdev(sharpes) if trials > 1 else 0.0)
    noise, noise_threshold = deflated_sharpe(best_returns, trials, 1 / sqrt(days) if days else 0.0)
    annual = sqrt(TRADING_DAYS)
    return {
        "trials": trials,
        "days": days,
        "best": best_name,
        "best_sharpe_annual": best_sharpe * annual,
        "alone": probabilistic_sharpe(best_returns),
        "strict": strict,
        "strict_threshold_annual": strict_threshold * annual,
        "noise": noise,
        "noise_threshold_annual": noise_threshold * annual,
        "ranking": [(name, sharpe * annual, probabilistic_sharpe(returns)) for name, returns, sharpe in rows],
    }


def variant_family(cfg: Config) -> list[tuple[str, Config, str]]:
    """Every variant this project has compared for a system, as (name, config, side):
    each rule side on its own, with and without the market filter, with and without
    strongest-first selection; then all rules together, long, short and both.

    Every rule side written in strategies.yaml counts, switched on or off: a rule that was
    tried and dropped is still a try, and leaving it out would make the survivor look surer."""
    from bot.learning.tuner import Unit, configure

    tried = {
        Unit(kind, side): dict(getattr(strategy, side).params)
        for kind, strategy in cfg.strategies.items()
        for side in ("long", "short")
        if getattr(strategy, side) is not None
    }

    def trading(units: dict) -> Config:
        variant = configure(cfg, units)
        for unit in units:
            variant.strategies[unit.kind].enabled = True
        return variant

    family = []
    for unit, params in tried.items():
        for market_filter in (False, True):
            for ranked in (False, True):
                variant = trading({unit: params})
                variant.settings.market_filter.enabled = market_filter
                variant.settings.rank_signals = ranked
                name = f"{unit.name}, filter {'on' if market_filter else 'off'}, {'strongest first' if ranked else 'first come'}"
                family.append((name, variant, "both"))
    for market_filter in (False, True):
        for side in ("long", "short", "both"):
            variant = trading(tried)
            variant.settings.market_filter.enabled = market_filter
            family.append((f"all rules, {side}, filter {'on' if market_filter else 'off'}", variant, side))
    return family
