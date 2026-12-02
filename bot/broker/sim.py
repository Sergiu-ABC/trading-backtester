"""Simulated broker for backtests.

Fill rules, chosen to be conservative:
- An entry decided on one bar fills at the NEXT bar's open, made worse by spread + slippage.
- If a bar touches both the stop and the target, the stop is assumed to have come first.
- A stop that the market gaps through fills at the open, not at the stop price.
- Targets fill at the target price minus the spread, with no better-than-asked fills.
"""
from __future__ import annotations

from datetime import date as Date

from bot.broker.base import ClosedTrade, Event, Order, Position
from bot.config import CostProfile


class SimBroker:
    def __init__(self, starting_equity: float, costs: CostProfile):
        self.starting_equity = starting_equity
        self.costs = costs
        self.realised = 0.0
        self.pending: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}
        self.exit_requests: dict[str, str] = {}  # symbol -> reason; filled at the next bar's open
        self.last: dict[str, float] = {}
        self._half_spread = costs.half_spread_bps / 10_000
        self._slippage = costs.slippage_bps / 10_000

    # --- account view -------------------------------------------------------------------
    def equity(self) -> float:
        unrealised = sum(
            p.order.direction * p.order.qty * (self.last[s] - p.entry_price) for s, p in self.positions.items()
        )
        return self.starting_equity + self.realised + unrealised

    def gross_exposure(self) -> float:
        held = sum(p.order.qty * self.last[s] for s, p in self.positions.items())
        return held + sum(o.qty * o.ref_price for o in self.pending.values())

    def open_count(self) -> int:
        return len(self.positions) + len(self.pending)

    def has_exposure(self, symbol: str) -> bool:
        return symbol in self.positions or symbol in self.pending

    def open_symbols(self) -> list[str]:
        return list(self.positions)

    # --- orders -------------------------------------------------------------------------
    def submit(self, order: Order) -> None:
        self.pending[order.symbol] = order

    def cancel_pending(self, symbol: str | None = None) -> list[Event]:
        symbols = [symbol] if symbol is not None else list(self.pending)
        return [("cancel", self.pending.pop(s), "session ending") for s in symbols if s in self.pending]

    def request_exit(self, symbol: str, reason: str) -> None:
        if symbol in self.positions:
            self.exit_requests.setdefault(symbol, reason)

    def close(self, symbol: str, ts, date: str, reason: str) -> Event | None:
        position = self.positions.get(symbol)
        if position is None:
            return None
        raw = self.last[symbol]
        fill = raw * (1 - position.order.direction * (self._half_spread + self._slippage))
        return ("exit", self._close(position, ts, date, raw, fill, reason))

    # --- market data --------------------------------------------------------------------
    def on_bar(self, symbol: str, ts, date: str, minute: int, o: float, h: float, l: float, c: float) -> list[Event]:
        events: list[Event] = []
        reason = self.exit_requests.pop(symbol, None)
        if reason is not None and symbol in self.positions:
            position = self.positions[symbol]
            fill = o * (1 - position.order.direction * (self._half_spread + self._slippage))
            events.append(("exit", self._close(position, ts, date, o, fill, reason)))
        entered_now = False
        order = self.pending.pop(symbol, None)
        if order is not None:
            d = order.direction
            if (o - order.stop) * d <= 0:
                events.append(("cancel", order, "opened beyond the stop"))
            elif order.target is not None and (order.target - o) * d <= 0:
                events.append(("cancel", order, "opened beyond the target"))
            else:
                fill = o * (1 + d * (self._half_spread + self._slippage))
                position = Position(order, ts, minute, o, fill, entry_date=date)
                self.positions[symbol] = position
                events.append(("entry", position))
                entered_now = True

        position = self.positions.get(symbol)
        if position is not None:
            order = position.order
            d = order.direction
            stop_hit = l <= order.stop if d > 0 else h >= order.stop
            target_hit = order.target is not None and (h >= order.target if d > 0 else l <= order.target)
            if stop_hit:
                gapped = not entered_now and (o - order.stop) * d < 0
                raw = o if gapped else order.stop
                position.worst = max(position.worst, (position.entry_ref - raw) * d)
                fill = raw * (1 - d * (self._half_spread + self._slippage))
                self.last[symbol] = c
                events.append(("exit", self._close(position, ts, date, raw, fill, "stop")))
                return events
            if target_hit:
                raw = order.target
                position.best = max(position.best, (raw - position.entry_ref) * d)
                fill = raw * (1 - d * self._half_spread)
                self.last[symbol] = c
                events.append(("exit", self._close(position, ts, date, raw, fill, "target")))
                return events
            position.best = max(position.best, (h - position.entry_ref) * d if d > 0 else (position.entry_ref - l))
            position.worst = max(position.worst, (position.entry_ref - l) if d > 0 else (h - position.entry_ref))
        self.last[symbol] = c
        return events

    def _close(self, position: Position, ts, date: str, raw_exit: float, fill: float, reason: str) -> ClosedTrade:
        order = position.order
        d, qty = order.direction, order.qty
        gross = d * qty * (raw_exit - position.entry_ref)
        at_fills = d * qty * (fill - position.entry_price)
        nights = (Date.fromisoformat(date) - Date.fromisoformat(position.entry_date)).days if position.entry_date else 0
        fees = (
            self.costs.commission_per_share * qty * 2
            + self.costs.fx_fee_bps_notional / 10_000 * qty * (position.entry_price + fill)
            + self.costs.fx_fee_pct_of_result / 100 * abs(at_fills)
            + self.costs.overnight_financing_pct_per_year / 100 / 365 * nights * qty * position.entry_price
        )
        net = at_fills - fees
        risk_per_share = abs(position.entry_ref - order.stop)
        risk = qty * risk_per_share
        self.realised += net
        del self.positions[order.symbol]
        self.exit_requests.pop(order.symbol, None)
        return ClosedTrade(
            order_id=order.id,
            decision_id=order.decision_id,
            symbol=order.symbol,
            strategy=order.strategy,
            direction=d,
            qty=qty,
            date=date,
            entry_ts=position.entry_ts,
            exit_ts=ts,
            entry_minute=position.entry_minute,
            entry_ref=position.entry_ref,
            entry_price=position.entry_price,
            exit_ref=raw_exit,
            exit_price=fill,
            stop=order.stop,
            target=order.target,
            exit_reason=reason,
            gross=gross,
            spread_slippage=gross - at_fills,
            fees=fees,
            net=net,
            r_multiple=net / risk if risk > 0 else 0.0,
            mfe_r=position.best / risk_per_share if risk_per_share > 0 else 0.0,
            mae_r=position.worst / risk_per_share if risk_per_share > 0 else 0.0,
            nights_held=nights,
        )
