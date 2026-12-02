"""Shared test setup. Tests build their own config so editing config/*.yaml cannot break them."""
from __future__ import annotations

import pytest

from bot.broker.base import ClosedTrade
from bot.config import Config
from bot.data.store import build_frame
from bot.data.synthetic import generate

SYMBOLS = ["AAA", "BBB", "CCC"]
MARKET = "MKT"


def make_config(**risk) -> Config:
    settings = {
        "account": {"starting_equity": 10_000},
        "universe": {"symbols": SYMBOLS, "market_symbol": MARKET},
        "risk": {
            "risk_per_trade_pct": 0.5, "max_daily_loss_pct": 2.0, "max_open_positions": 3,
            "max_trades_per_day": 6, "max_consecutive_losses": 3, "max_position_pct": 50,
            "max_leverage": 1.0, **risk,
        },
        "goal": {"max_drawdown_pct": 10, "min_trades": 5},
        "costs": {
            "profile": "shares",
            "profiles": {
                "free": {"half_spread_bps": 0, "slippage_bps": 0},
                "shares": {"half_spread_bps": 1, "slippage_bps": 1, "fx_fee_bps_notional": 15},
                "cfd": {"half_spread_bps": 3, "slippage_bps": 1, "fx_fee_pct_of_result": 0.5, "max_leverage": 5},
            },
        },
    }
    orb = {"range_minutes": 15, "target_r": 2.0, "min_rvol": 1.0, "min_range_pct": 0.3,
           "max_range_pct": 3.0, "cutoff_minute": 120}
    vwap = {"band_sigma": 2.0, "stop_sigma": 1.0, "min_minute": 30, "cutoff_minute": 330,
            "max_trades_per_day": 2, "min_sigma_pct": 0.15}
    orb_bounds = {"range_minutes": [5, 60], "target_r": [1.0, 4.0], "min_rvol": [0.0, 3.0],
                  "min_range_pct": [0.1, 1.0], "max_range_pct": [1.0, 6.0], "cutoff_minute": [30, 240]}
    vwap_bounds = {"band_sigma": [1.0, 3.5], "stop_sigma": [0.5, 2.5], "min_minute": [15, 120],
                   "cutoff_minute": [120, 330], "max_trades_per_day": [1, 4], "min_sigma_pct": [0.05, 0.5]}
    strategies = {
        "orb": {"long": {"params": orb}, "short": {"params": orb}, "bounds": orb_bounds},
        "vwap_reversion": {"long": {"params": vwap}, "short": {"params": vwap}, "bounds": vwap_bounds},
    }
    return Config(settings=settings, strategies=strategies)


def make_frame(cfg: Config, days: int = 30, seed: int = 1):
    session = cfg.settings.session
    bars = generate([MARKET, *SYMBOLS], days, cfg.settings.data.bar_minutes, session, seed=seed)
    return build_frame(bars, session, MARKET)


def make_trade(net: float, date: str = "2024-01-02", exit_ts: str = "", direction: int = 1) -> ClosedTrade:
    return ClosedTrade(
        order_id=1, decision_id=1, symbol="AAA", strategy="test", direction=direction, qty=1, date=date,
        entry_ts=exit_ts, exit_ts=exit_ts or date, entry_minute=30, entry_ref=100, entry_price=100,
        exit_ref=100 + net, exit_price=100 + net, stop=99, target=None, exit_reason="target",
        gross=net, spread_slippage=0, fees=0, net=net, r_multiple=net, mfe_r=0, mae_r=0,
    )


@pytest.fixture
def cfg() -> Config:
    return make_config()


@pytest.fixture(scope="session")
def frame():
    return make_frame(make_config())
