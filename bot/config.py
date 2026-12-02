"""Loads and validates config/settings.yaml and config/strategies.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parent.parent


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Account(_Model):
    starting_equity: float = Field(gt=0)


class Universe(_Model):
    symbols: list[str] = Field(min_length=1)
    market_symbol: str = "SPY"


class DataCfg(_Model):
    feed: Literal["iex", "sip"] = "iex"
    bar_minutes: int = Field(default=5, ge=1, le=59)
    daily_bars: bool = False  # True = one bar per day; bar_minutes is then ignored
    history_days: int = Field(default=730, ge=5)
    warmup_days: int = Field(default=10, ge=0)  # days replayed before a test window for the indicators
    holdout_days: int = Field(default=0, ge=0)  # most recent days locked away for one final exam
    dir: str = "data/bars"

    @property
    def bar_label(self) -> str:
        return "1day" if self.daily_bars else f"{self.bar_minutes}min"


def _hhmm(text: str) -> int:
    hours, minutes = text.split(":")
    return int(hours) * 60 + int(minutes)


class Session(_Model):
    timezone: str = "America/New_York"
    open: str = "09:30"
    close: str = "16:00"
    entry_start_minute: int = 5
    entry_end_minute: int = 330
    flatten_minute: int = 385
    hold_overnight: bool = False  # True = positions stay open across days; flatten_minute is ignored

    @model_validator(mode="after")
    def _check_order(self) -> "Session":
        if not 0 <= self.entry_start_minute < self.entry_end_minute < self.flatten_minute:
            raise ValueError("need entry_start_minute < entry_end_minute < flatten_minute")
        if self.flatten_minute >= self.length_minutes:
            raise ValueError("flatten_minute must be before the session close")
        return self

    @property
    def open_minute_of_day(self) -> int:
        return _hhmm(self.open)

    @property
    def length_minutes(self) -> int:
        return _hhmm(self.close) - _hhmm(self.open)


class Risk(_Model):
    risk_per_trade_pct: float = Field(gt=0, le=5)
    max_daily_loss_pct: float = Field(gt=0)
    max_open_positions: int = Field(ge=1)
    max_trades_per_day: int = Field(ge=1)
    max_consecutive_losses: int = Field(ge=1)
    max_position_pct: float = Field(gt=0)
    max_leverage: float = Field(gt=0)
    allow_long: bool = True
    allow_short: bool = True
    fractional_shares: bool = False
    kill_switch_file: str = "data/STOP"


class Goal(_Model):
    max_drawdown_pct: float = Field(gt=0)
    min_trades: int = Field(ge=1)


class CostProfile(_Model):
    half_spread_bps: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)
    fx_fee_bps_notional: float = Field(default=0.0, ge=0)
    fx_fee_pct_of_result: float = Field(default=0.0, ge=0)
    commission_per_share: float = Field(default=0.0, ge=0)
    overnight_financing_pct_per_year: float = Field(default=0.0, ge=0)  # charged per night held
    max_leverage: float = Field(default=1.0, gt=0)


class Costs(_Model):
    profile: str
    profiles: dict[str, CostProfile]

    @model_validator(mode="after")
    def _check_profile(self) -> "Costs":
        if self.profile not in self.profiles:
            raise ValueError(f"costs.profile '{self.profile}' is not defined in costs.profiles")
        return self

    @property
    def active(self) -> CostProfile:
        return self.profiles[self.profile]


class Tuning(_Model):
    train_days: int = Field(default=120, ge=5)
    validate_days: int = Field(default=40, ge=2)
    step_days: int = Field(default=20, ge=1)
    trials: int = Field(default=30, ge=1)
    min_train_trades: int = Field(default=30, ge=1)
    min_validate_trades: int = Field(default=10, ge=1)
    min_improvement: float = Field(default=0.5, ge=0)
    max_step_pct: float = Field(default=25.0, gt=0, le=100)


class MarketFilter(_Model):
    """Long trades only while the market symbol is above its average, shorts only while below."""

    enabled: bool = False
    trend_days: int = Field(default=200, ge=2)


class Settings(_Model):
    mode: Literal["backtest", "paper", "live"] = "backtest"
    tuning: Tuning = Tuning()
    market_filter: MarketFilter = MarketFilter()
    rank_signals: bool = False  # True: signals from the same moment get free slots strongest-first
    active_system: str | None = None  # the config set the bot actually trades and the dashboard shows
    account: Account
    universe: Universe
    data: DataCfg = DataCfg()
    session: Session = Session()
    risk: Risk
    goal: Goal
    costs: Costs
    db_path: str = "data/bot.db"


class StrategySide(_Model):
    enabled: bool = True
    params: dict[str, float]


class StrategyCfg(_Model):
    enabled: bool = True
    long: StrategySide | None = None
    short: StrategySide | None = None
    bounds: dict[str, tuple[float, float]] = {}

    @model_validator(mode="after")
    def _check_bounds(self) -> "StrategyCfg":
        for side_name in ("long", "short"):
            side = getattr(self, side_name)
            if side is None:
                continue
            for key, value in side.params.items():
                if key in self.bounds:
                    low, high = self.bounds[key]
                    if not low <= value <= high:
                        raise ValueError(f"{side_name}.{key}={value} is outside its bounds [{low}, {high}]")
        return self


class Config(_Model):
    settings: Settings
    strategies: dict[str, StrategyCfg]


def merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`, section by section."""
    out = dict(base)
    for key, value in override.items():
        both_dicts = isinstance(value, dict) and isinstance(base.get(key), dict)
        out[key] = merge(base[key], value) if both_dicts else value
    return out


def load_config(root: Path = ROOT, system: str | None = None) -> Config:
    """The base config is the intraday system. A named system (for example "swing") lives in
    config/<system>/: its settings.yaml lists only what differs, its strategies.yaml replaces the rules."""
    folder = root / "config"
    settings = yaml.safe_load((folder / "settings.yaml").read_text(encoding="utf-8"))
    strategies_file = folder / "strategies.yaml"
    if system:
        strategies_file = folder / system / "strategies.yaml"
        if not strategies_file.exists():
            raise FileNotFoundError(f"no config set '{system}': {strategies_file} is missing")
        override = folder / system / "settings.yaml"
        if override.exists():
            settings = merge(settings, yaml.safe_load(override.read_text(encoding="utf-8")) or {})
    strategies = yaml.safe_load(strategies_file.read_text(encoding="utf-8"))
    return Config(settings=settings, strategies=strategies)
