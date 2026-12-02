"""Hard limits and position sizing. Every order passes through here; learning never edits this."""
from __future__ import annotations

from dataclasses import dataclass
from math import floor
from pathlib import Path

from bot.broker.base import Broker, ClosedTrade
from bot.config import CostProfile, Risk, Session
from bot.strategy.base import Signal
from bot.strategy.indicators import SymbolState


@dataclass(slots=True)
class Verdict:
    ok: bool
    qty: float = 0.0
    reason: str = ""


class RiskManager:
    def __init__(self, risk: Risk, session: Session, costs: CostProfile, kill_file: Path | None = None):
        self.risk = risk
        self.session = session
        self.max_leverage = min(risk.max_leverage, costs.max_leverage)
        self.kill_file = kill_file  # None in backtests, so a leftover file cannot blank a test
        self.day_start_equity = 0.0
        self.entries_today = 0
        self.consecutive_losses = 0

    def start_day(self, equity: float) -> None:
        self.day_start_equity = equity
        self.entries_today = 0
        self.consecutive_losses = 0

    def on_trade_closed(self, trade: ClosedTrade) -> None:
        self.consecutive_losses = self.consecutive_losses + 1 if trade.net < 0 else 0

    def evaluate(self, signal: Signal, s: SymbolState, broker: Broker) -> Verdict:
        r = self.risk
        if self.kill_file is not None and self.kill_file.exists():
            return Verdict(False, reason="kill switch is on")
        if signal.direction > 0 and not r.allow_long:
            return Verdict(False, reason="long trades are switched off")
        if signal.direction < 0 and not r.allow_short:
            return Verdict(False, reason="short trades are switched off")
        if not self.session.entry_start_minute <= s.minute <= self.session.entry_end_minute:
            return Verdict(False, reason="outside the entry window")
        if broker.has_exposure(s.symbol):
            return Verdict(False, reason="already in this stock")
        equity = broker.equity()
        if equity <= self.day_start_equity * (1 - r.max_daily_loss_pct / 100):
            return Verdict(False, reason="daily loss limit reached")
        if self.consecutive_losses >= r.max_consecutive_losses:
            return Verdict(False, reason="too many losses in a row today")
        if self.entries_today >= r.max_trades_per_day:
            return Verdict(False, reason="daily trade limit reached")
        if broker.open_count() >= r.max_open_positions:
            return Verdict(False, reason="maximum open positions reached")

        price = s.close
        risk_per_share = (price - signal.stop) * signal.direction
        if risk_per_share <= 0:
            return Verdict(False, reason="stop is on the wrong side of the price")
        qty = equity * r.risk_per_trade_pct / 100 / risk_per_share
        qty = min(qty, equity * r.max_position_pct / 100 / price)
        qty = min(qty, (equity * self.max_leverage - broker.gross_exposure()) / price)
        qty = floor(qty * 1000) / 1000 if r.fractional_shares else floor(qty)
        if qty <= 0:
            return Verdict(False, reason="position size would be below the minimum")
        self.entries_today += 1
        return Verdict(True, qty=qty)
