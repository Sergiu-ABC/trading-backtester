import random
from math import sqrt

import pytest

from bot.learning.significance import (
    daily_returns, deflated_sharpe, expected_best_by_luck, luck_report, probabilistic_sharpe, variant_family,
)
from tests.conftest import make_config


def _returns(mean: float, days: int = 1000, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mean, 0.01) for _ in range(days)]


def test_probabilistic_sharpe_matches_intuition():
    assert probabilistic_sharpe(_returns(0.002)) > 0.99        # strong, steady profit: almost surely real
    assert probabilistic_sharpe(_returns(-0.002)) < 0.01
    assert 0.2 < probabilistic_sharpe(_returns(0.0)) < 0.8     # no edge: a coin flip
    assert probabilistic_sharpe([0.0] * 50) is None            # nothing happened: cannot be judged
    weak_short, weak_long = _returns(0.0004, days=250), _returns(0.0004, days=4000)
    assert probabilistic_sharpe(weak_long) > probabilistic_sharpe(weak_short)   # same edge, more days, more certainty


def test_hand_calculation_for_normal_returns():
    returns = [0.01, -0.005, 0.012, -0.004, 0.008, -0.006, 0.011, -0.003]
    count = len(returns)
    mean = sum(returns) / count
    spread = sqrt(sum((r - mean) ** 2 for r in returns) / count)
    sharpe = mean / spread
    skew = sum((r - mean) ** 3 for r in returns) / count / spread**3
    kurtosis = sum((r - mean) ** 4 for r in returns) / count / spread**4
    z = sharpe * sqrt(count - 1) / sqrt(1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2)
    from statistics import NormalDist
    assert probabilistic_sharpe(returns) == pytest.approx(NormalDist().cdf(z))


def test_luck_threshold_grows_with_the_number_of_tries():
    thresholds = [expected_best_by_luck(n, 0.5) for n in (2, 10, 50, 250)]
    assert thresholds == sorted(thresholds) and thresholds[0] > 0
    assert expected_best_by_luck(50, 0.5) == pytest.approx(1.14, abs=0.02)   # the textbook figure
    assert expected_best_by_luck(1, 0.5) == 0 and expected_best_by_luck(50, 0.0) == 0


def test_deflating_never_raises_confidence():
    returns = _returns(0.0008)
    alone = probabilistic_sharpe(returns)
    few, _ = deflated_sharpe(returns, 5, 1 / sqrt(len(returns)))
    many, _ = deflated_sharpe(returns, 200, 1 / sqrt(len(returns)))
    assert alone > few > many


def test_best_of_many_lucky_variants_is_not_convincing():
    lucky = [(f"variant {i}", _returns(0.0, days=500, seed=i)) for i in range(40)]   # 40 variants, none has an edge
    report = luck_report(lucky)
    assert report["trials"] == 40 and report["best_sharpe_annual"] > 0.5             # the best LOOKS good...
    assert report["alone"] > 0.85                                                    # ...and passes when judged alone
    assert report["strict"] < 0.75 and report["noise"] < 0.75                        # ...but not after the correction
    real = luck_report([("real edge", _returns(0.002, days=500, seed=99)), *lucky])
    assert real["best"] == "real edge" and real["noise"] > 0.95


def test_daily_returns_and_family():
    assert daily_returns(100, [("a", 110), ("b", 99)]) == pytest.approx([0.10, -0.10])
    family = variant_family(make_config())
    assert len(family) == 4 * 4 + 6                      # 4 rule sides x filter x ranking, plus 6 combined
    assert len({name for name, _, _ in family}) == len(family)


def test_family_counts_rules_that_were_tried_and_switched_off():
    from bot.strategy.base import build_strategies

    cfg = make_config()
    cfg.strategies["orb"].enabled = False                # a whole rule dropped
    cfg.strategies["vwap_reversion"].short.enabled = False   # one side of another dropped
    family = variant_family(cfg)
    assert len(family) == 4 * 4 + 6                      # still every rule side that was ever written down
    trading = {name: [s.name for s in build_strategies(variant.strategies)] for name, variant, _ in family}
    assert trading["orb_short, filter off, first come"] == ["orb_short"]             # the dropped rule really runs
    assert trading["vwap_reversion_short, filter on, strongest first"] == ["vwap_reversion_short"]
    assert trading["all rules, both, filter off"] == ["orb_long", "orb_short", "vwap_reversion_long", "vwap_reversion_short"]
    assert [s.name for s in build_strategies(cfg.strategies)] == ["vwap_reversion_long"]   # the config itself is untouched
