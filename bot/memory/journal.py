"""Writes every decision, order, fill and trade to the database."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from bot.broker.base import ClosedTrade, Order
from bot.memory.db import connect


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(ts) -> str:
    return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)


class NullJournal:
    """Keeps nothing. Used where thousands of throwaway backtests run (tuning, tests)."""

    def __init__(self):
        self._next = 0

    def _id(self) -> int:
        self._next += 1
        return self._next

    def start_run(self, mode, label, cost_profile, settings_json, params) -> int:
        return 0

    def use_params(self, params, source="user", reason="read from config/strategies.yaml", evidence=None) -> int:
        return 0

    def decision(self, **fields) -> int:
        return self._id()

    def order(self, order_fields: dict) -> int:
        return self._id()

    def order_status(self, order_id, status, reason="") -> None: ...
    def fill(self, order_id, ts, symbol, side, qty, ref_price, price) -> None: ...
    def trade(self, trade: ClosedTrade) -> None: ...
    def day(self, date, equity, day_pnl, trades) -> None: ...
    def finish_run(self, metrics: dict) -> None: ...
    def close(self) -> None: ...


class Journal(NullJournal):
    def __init__(self, db_path: Path):
        super().__init__()
        self.db = connect(db_path)
        self.run_id = 0
        self.param_version_id: int | None = None

    def start_run(self, mode: str, label: str, cost_profile: str, settings_json: str, params: dict) -> int:
        self.use_params(params)
        cursor = self.db.execute(
            "INSERT INTO runs (mode, label, started_at, param_version_id, cost_profile, settings_json)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (mode, label, _now(), self.param_version_id, cost_profile, settings_json),
        )
        self.run_id = cursor.lastrowid
        return self.run_id

    def use_params(self, params: dict, source: str = "user", reason: str = "read from config/strategies.yaml",
                   evidence: dict | None = None) -> int:
        """Trades from here on belong to this parameter set. Each distinct set is stored once,
        with who produced it and why, so any trade can be traced back to its rules."""
        text = json.dumps(params, sort_keys=True)
        digest = hashlib.sha256(text.encode()).hexdigest()
        row = self.db.execute("SELECT id FROM param_versions WHERE params_hash = ?", (digest,)).fetchone()
        if row:
            self.param_version_id = row["id"]
        else:
            cursor = self.db.execute(
                "INSERT INTO param_versions (created_at, source, reason, params_json, params_hash, evidence_json)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (_now(), source, reason, text, digest, json.dumps(evidence) if evidence else None),
            )
            self.param_version_id = cursor.lastrowid
        return self.param_version_id

    def decision(self, *, ts, date, minute, symbol, strategy, direction, taken, reason, skip_reason,
                 ref_price, stop, target, qty, features) -> int:
        cursor = self.db.execute(
            "INSERT INTO decisions (run_id, ts, date, minute, symbol, strategy, direction, taken, reason,"
            " skip_reason, ref_price, stop, target, qty, features_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self.run_id, _iso(ts), date, minute, symbol, strategy, direction, int(taken), reason,
             skip_reason, ref_price, stop, target, qty, json.dumps(features)),
        )
        return cursor.lastrowid

    def order(self, order_fields: dict) -> int:
        f = order_fields
        cursor = self.db.execute(
            "INSERT INTO orders (run_id, decision_id, ts, symbol, direction, qty, stop, target, status)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
            (self.run_id, f["decision_id"], _iso(f["ts"]), f["symbol"], f["direction"], f["qty"],
             f["stop"], f["target"]),
        )
        return cursor.lastrowid

    def order_status(self, order_id: int, status: str, reason: str = "") -> None:
        self.db.execute("UPDATE orders SET status = ?, status_reason = ? WHERE id = ?", (status, reason, order_id))

    def fill(self, order_id, ts, symbol, side, qty, ref_price, price) -> None:
        self.db.execute(
            "INSERT INTO fills (run_id, order_id, ts, symbol, side, qty, ref_price, price)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (self.run_id, order_id, _iso(ts), symbol, side, qty, ref_price, price),
        )

    def trade(self, t: ClosedTrade) -> None:
        self.db.execute(
            "INSERT INTO trades (run_id, decision_id, order_id, param_version_id, symbol, strategy, direction,"
            " qty, date, entry_ts, exit_ts, entry_minute, entry_price, exit_price, stop, target, exit_reason,"
            " gross, spread_slippage, fees, net, r_multiple, mfe_r, mae_r)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (self.run_id, t.decision_id, t.order_id, self.param_version_id, t.symbol, t.strategy, t.direction,
             t.qty, t.date, _iso(t.entry_ts), _iso(t.exit_ts), t.entry_minute, t.entry_price, t.exit_price,
             t.stop, t.target, t.exit_reason, t.gross, t.spread_slippage, t.fees, t.net, t.r_multiple,
             t.mfe_r, t.mae_r),
        )

    def day(self, date: str, equity: float, day_pnl: float, trades: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO equity (run_id, date, equity, day_pnl, trades) VALUES (?, ?, ?, ?, ?)",
            (self.run_id, date, equity, day_pnl, trades),
        )
        self.db.commit()

    def finish_run(self, metrics: dict) -> None:
        self.db.execute(
            "UPDATE runs SET finished_at = ?, metrics_json = ? WHERE id = ?",
            (_now(), json.dumps(metrics), self.run_id),
        )
        self.db.commit()

    def close(self) -> None:
        self.db.commit()
        self.db.close()
