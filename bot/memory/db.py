"""The bot's permanent memory: one SQLite file. Tables are only ever added to, never wiped."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS param_versions (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,            -- user | tuner | reviewer
    reason TEXT NOT NULL,
    params_json TEXT NOT NULL,
    params_hash TEXT NOT NULL UNIQUE,
    evidence_json TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    mode TEXT NOT NULL,              -- backtest | paper | live
    label TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    param_version_id INTEGER REFERENCES param_versions(id),
    cost_profile TEXT,
    settings_json TEXT,
    metrics_json TEXT
);
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    ts TEXT NOT NULL,
    date TEXT NOT NULL,
    minute INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction INTEGER NOT NULL,      -- 1 long, -1 short
    taken INTEGER NOT NULL,          -- 1 = order sent, 0 = skipped
    reason TEXT,                     -- why the strategy signalled
    skip_reason TEXT,                -- why risk limits refused it
    ref_price REAL, stop REAL, target REAL, qty REAL,
    features_json TEXT               -- market conditions at that moment
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    decision_id INTEGER REFERENCES decisions(id),
    ts TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction INTEGER NOT NULL,
    qty REAL NOT NULL,
    stop REAL, target REAL,
    status TEXT NOT NULL,            -- pending | filled | cancelled
    status_reason TEXT
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    order_id INTEGER REFERENCES orders(id),
    ts TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,              -- entry | exit
    qty REAL NOT NULL,
    ref_price REAL NOT NULL,         -- market price
    price REAL NOT NULL              -- price obtained
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    decision_id INTEGER REFERENCES decisions(id),
    order_id INTEGER REFERENCES orders(id),
    param_version_id INTEGER REFERENCES param_versions(id),
    symbol TEXT NOT NULL,
    strategy TEXT NOT NULL,
    direction INTEGER NOT NULL,
    qty REAL NOT NULL,
    date TEXT NOT NULL,
    entry_ts TEXT, exit_ts TEXT, entry_minute INTEGER,
    entry_price REAL, exit_price REAL, stop REAL, target REAL,
    exit_reason TEXT,
    gross REAL, spread_slippage REAL, fees REAL, net REAL,
    r_multiple REAL, mfe_r REAL, mae_r REAL
);
CREATE TABLE IF NOT EXISTS equity (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    date TEXT NOT NULL,
    equity REAL NOT NULL,
    day_pnl REAL NOT NULL,
    trades INTEGER NOT NULL,
    PRIMARY KEY (run_id, date)
);
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence_json TEXT,
    status TEXT NOT NULL             -- proposed | active | retired
);
CREATE TABLE IF NOT EXISTS updates (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,                -- UTC
    kind TEXT NOT NULL,              -- update (from the bot) | you (typed by the owner) | reply
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_decisions_run ON decisions(run_id);
CREATE INDEX IF NOT EXISTS idx_trades_run ON trades(run_id);
"""


_prepared: set[str] = set()


def connect(path: Path) -> sqlite3.Connection:
    """Open the database. The first time in this process (or for a new file) it also creates any
    missing tables and switches on write-ahead logging, so the dashboard can keep reading while
    the bot is writing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path)
    prepare = key not in _prepared or not path.exists()
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    if prepare:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.executescript(SCHEMA)
        _prepared.add(key)
    return connection
