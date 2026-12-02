"""What the engine needs from any broker, simulated or real."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class Order:
    """An entry order with its protective stop and optional target attached."""

    id: int
    symbol: str
    direction: int  # +1 long, -1 short
    qty: float
    stop: float
    target: float | None
    strategy: str
    decision_id: int
    ref_price: float  # price when the decision was made
    ts: object
    max_hold_bars: int | None = None  # exit after this many bars if nothing else ended the trade


@dataclass(slots=True)
class Position:
    order: Order
    entry_ts: object
    entry_minute: int
    entry_ref: float  # market price at entry, before costs
    entry_price: float  # price actually paid, after spread and slippage
    best: float = 0.0  # furthest move in our favour, per share
    worst: float = 0.0  # furthest move against us, per share
    entry_date: str = ""


@dataclass(slots=True)
class ClosedTrade:
    order_id: int
    decision_id: int
    symbol: str
    strategy: str
    direction: int
    qty: float
    date: str
    entry_ts: object
    exit_ts: object
    entry_minute: int
    entry_ref: float
    entry_price: float
    exit_ref: float
    exit_price: float
    stop: float
    target: float | None
    exit_reason: str  # stop | target | rule_exit | time_exit | session_end | end_of_test
    gross: float  # result at market prices, before any cost
    spread_slippage: float  # cost of spread and slippage
    fees: float  # currency conversion, commission and overnight financing
    net: float  # gross - spread_slippage - fees
    r_multiple: float  # net / amount risked
    mfe_r: float  # best point during the trade, in units of risk
    mae_r: float  # worst point during the trade, in units of risk
    nights_held: int = 0  # calendar nights between entry and exit


# Events returned by a broker: ("entry", Position) | ("cancel", Order, reason) | ("exit", ClosedTrade)
Event = tuple


class Broker(Protocol):
    def equity(self) -> float: ...
    def gross_exposure(self) -> float: ...
    def open_count(self) -> int: ...
    def has_exposure(self, symbol: str) -> bool: ...
    def submit(self, order: Order) -> None: ...
    def close(self, symbol: str, ts, date: str, reason: str) -> Event | None: ...
    def request_exit(self, symbol: str, reason: str) -> None: ...  # close at the next bar's open
    def cancel_pending(self, symbol: str | None = None) -> list[Event]: ...
    def open_symbols(self) -> list[str]: ...
