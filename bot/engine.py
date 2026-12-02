"""The event loop. Backtest, paper and live all feed bars into the same `on_bar`."""
from __future__ import annotations

from bot.broker.base import Broker, ClosedTrade, Event, Order
from bot.memory.journal import NullJournal
from bot.risk import RiskManager, Verdict
from bot.strategy.base import Strategy
from bot.strategy.indicators import SymbolState, snapshot


class Engine:
    def __init__(
        self,
        broker: Broker,
        strategies: list[Strategy],
        risk: RiskManager,
        journal: NullJournal,
        tradable: set[str],
        market_symbol: str,
        flatten_minute: int,
        trade_from: str | None = None,
        hold_overnight: bool = False,
        market_filter_days: int | None = None,
        rank_signals: bool = False,
    ):
        # False: signals are decided the moment they appear. True: all signals from the same
        # moment are collected first, then given the free slots best-first: rules in the order
        # they are listed in strategies.yaml, and within a rule the strongest signal first.
        self.rank_signals = rank_signals
        self._candidates: list[tuple] = []
        self._candidates_ts = None
        # If set: longs only while the market symbol is above its average of this many days,
        # shorts only while it is below.
        self.market_filter_days = market_filter_days
        self.broker = broker
        self.strategies = strategies
        self.risk = risk
        self.journal = journal
        self.tradable = tradable
        self.market_symbol = market_symbol
        self.flatten_minute = flatten_minute
        # Days before `trade_from` only warm up the indicators: no trading, nothing recorded.
        self.trade_from = trade_from
        # False: everything is closed before the end of each day. True: positions run for days.
        self.hold_overnight = hold_overnight
        self.states: dict[str, SymbolState] = {}
        # Kept only if a rule compares today's volatility with the symbol's own past.
        self._volatility_days = max((strategy.volatility_days for strategy in strategies), default=0)
        # Above 0 only if a rule trades just the most traded symbols: the days that ranking looks back.
        self._traded_rank_days = max((strategy.traded_rank_days for strategy in strategies), default=0)
        self.date: str | None = None
        self.last_ts = None
        self.trades: list[ClosedTrade] = []
        self.daily: list[tuple[str, float]] = []  # (date, equity at the end of that day)
        self.decisions: list[tuple] = []  # compact log, also used by the no-look-ahead test
        self._trades_at_day_start = 0
        self._by_name = {strategy.name: strategy for strategy in strategies}
        self._priority = {strategy.name: number for number, strategy in enumerate(strategies)}
        self._open: dict[str, list] = {}  # symbol -> [owning strategy, max bars to hold, bars held]

    def on_bar(self, symbol: str, date: str, minute: int, ts, o: float, h: float, l: float, c: float, v: float) -> None:
        if self._candidates and ts != self._candidates_ts:
            self._flush()  # the previous moment is complete: hand out its slots before anything fills
        if date != self.date:
            if self.date is not None:
                self.end_session()
                if self._traded_rank_days:
                    self._rank_by_traded_value()
            self.date = date
            self._trades_at_day_start = len(self.trades)
            self.risk.start_day(self.broker.equity())
        self.last_ts = ts

        # 1. Orders and exits decided on earlier bars fill here, before any strategy sees this bar.
        for event in self.broker.on_bar(symbol, ts, date, minute, o, h, l, c):
            self._handle(event)

        # 2. Update the indicators with the completed bar.
        state = self.states.get(symbol)
        if state is None:
            state = self.states[symbol] = SymbolState(symbol, volatility_days=self._volatility_days)
        state.update(date, minute, ts, o, h, l, c, v)
        if symbol not in self.tradable or (self.trade_from is not None and date < self.trade_from):
            return

        # 3. Intraday only: near the close, get flat and take no new trades.
        if not self.hold_overnight and minute >= self.flatten_minute:
            for event in self.broker.cancel_pending(symbol):
                self._handle(event)
            event = self.broker.close(symbol, ts, date, "time_exit")
            if event:
                self._handle(event)
            return

        # 4. Manage an open position: the strategy's own exit rule, then the holding-time limit.
        held = self._open.get(symbol)
        if held is not None:
            held[2] += 1
            strategy, max_bars, bars = held
            if strategy is not None and strategy.should_exit(state):
                self.broker.request_exit(symbol, "rule_exit")
            elif max_bars and bars >= max_bars:
                self.broker.request_exit(symbol, "time_exit")

        # 5. Ask each strategy for new trades, then let the risk limits decide.
        market = self.states.get(self.market_symbol)
        for strategy in self.strategies:
            signal = strategy.on_bar(state)
            if signal is None:
                continue
            candidate = (strategy, signal, state, ts, date, minute, c, snapshot(state, market),
                         self._market_block(signal.direction, market))
            if self.rank_signals:
                self._candidates.append(candidate)
                self._candidates_ts = ts
            else:
                self._decide(*candidate)

    def _rank_by_traded_value(self) -> None:
        """Number the tradable symbols by the money that changed hands in them lately, 1 = the most.
        Called when a new day's first bar arrives, before any state has seen it, so the ranking
        a rule reads today rests on completed days only."""
        values = []
        for symbol in self.tradable:
            state = self.states.get(symbol)
            if state is None:
                continue
            state.traded_rank = None
            value = state.average_traded_value(self._traded_rank_days)
            if value is not None:
                values.append((value, symbol))
        for rank, (_, symbol) in enumerate(sorted(values, reverse=True), start=1):
            self.states[symbol].traded_rank = rank

    def _flush(self) -> None:
        """Decide the collected signals best-first. In live trading, call this once all bars of a moment are in."""
        candidates, self._candidates = self._candidates, []
        candidates.sort(key=lambda item: (self._priority[item[0].name], -item[1].strength))  # stable for ties
        for candidate in candidates:
            self._decide(*candidate)

    def _decide(self, strategy: Strategy, signal, state: SymbolState, ts, date: str, minute: int, price: float,
                features: dict, blocked: str | None) -> None:
        """Risk limits accept or refuse one signal; either way it is written to the journal."""
        verdict = Verdict(False, reason=blocked) if blocked else self.risk.evaluate(signal, state, self.broker)
        symbol = state.symbol
        decision_id = self.journal.decision(
            ts=ts, date=date, minute=minute, symbol=symbol, strategy=strategy.name,
            direction=signal.direction, taken=verdict.ok, reason=signal.reason,
            skip_reason=verdict.reason, ref_price=price, stop=signal.stop, target=signal.target,
            qty=verdict.qty, features=features,
        )
        self.decisions.append((date, minute, symbol, strategy.name, signal.direction, verdict.ok, verdict.reason))
        if not verdict.ok:
            return
        fields = dict(decision_id=decision_id, ts=ts, symbol=symbol, direction=signal.direction,
                      qty=verdict.qty, stop=signal.stop, target=signal.target)
        order_id = self.journal.order(fields)
        self.broker.submit(Order(id=order_id, strategy=strategy.name, ref_price=price,
                                 max_hold_bars=signal.max_hold_bars, **fields))

    def _market_block(self, direction: int, market: SymbolState | None) -> str | None:
        """Why the market filter refuses a trade in this direction, or None if it allows it."""
        days = self.market_filter_days
        if not days:
            return None
        trend = market.sma(days) if market is not None and market.date == self.date else None
        if trend is None:
            return "market filter: market trend not known yet"
        if direction > 0 and market.close <= trend:
            return f"market filter: {self.market_symbol} is below its {days}-day average"
        if direction < 0 and market.close >= trend:
            return f"market filter: {self.market_symbol} is above its {days}-day average"
        return None

    def end_session(self, final: bool = False) -> None:
        """Record the day. Intraday (or at the very end of a test) nothing stays open:
        waiting orders are cancelled and open positions closed."""
        if self.date is None or (self.trade_from is not None and self.date < self.trade_from):
            return
        self._flush()
        if final or not self.hold_overnight:
            for event in self.broker.cancel_pending():
                self._handle(event)
            for symbol in self.broker.open_symbols():
                event = self.broker.close(symbol, self.last_ts, self.date, "end_of_test" if self.hold_overnight else "session_end")
                if event:
                    self._handle(event)
        equity = self.broker.equity()
        day_trades = self.trades[self._trades_at_day_start:]
        self.daily.append((self.date, equity))
        self.journal.day(self.date, equity, sum(t.net for t in day_trades), len(day_trades))

    def _handle(self, event: Event) -> None:
        kind = event[0]
        if kind == "entry":
            position = event[1]
            order = position.order
            self._open[order.symbol] = [self._by_name.get(order.strategy), order.max_hold_bars, 0]
            self.journal.order_status(order.id, "filled")
            self.journal.fill(order.id, position.entry_ts, order.symbol, "entry", order.qty,
                              position.entry_ref, position.entry_price)
        elif kind == "cancel":
            self.journal.order_status(event[1].id, "cancelled", event[2])
        elif kind == "exit":
            trade: ClosedTrade = event[1]
            self._open.pop(trade.symbol, None)
            self.trades.append(trade)
            self.risk.on_trade_closed(trade)
            self.journal.fill(trade.order_id, trade.exit_ts, trade.symbol, "exit", trade.qty,
                              trade.exit_ref, trade.exit_price)
            self.journal.trade(trade)
