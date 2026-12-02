"""Everything the dashboard shows, gathered into one JSON-ready dict. Read-only."""
from __future__ import annotations

import json
from functools import lru_cache
from math import isfinite
from pathlib import Path

from bot.config import ROOT, Config, load_config
from bot.memory.db import connect
from bot.strategy.base import LONG, SHORT, strategy_class

SHOWN_METRICS = ("trades", "win_rate_pct", "gross", "costs", "net", "return_pct", "max_drawdown_pct")
EVIDENCE = (
    ("final exam", "Final exam", "One year the rule had never been tested or chosen on."),
    ("backtest", "Long test", "The years the rule was chosen on, so this one flatters it."),
)


def _clean(value):
    """JSON cannot carry infinity or NaN; the browser would refuse the whole reply."""
    return None if isinstance(value, float) and not isfinite(value) else value


def describe_system(cfg: Config, name: str | None) -> dict:
    """The active rules and limits in plain words."""
    settings = cfg.settings
    rules: list[str] = []
    for kind, strategy in cfg.strategies.items():
        if not strategy.enabled:
            continue
        for direction, side in ((LONG, strategy.long), (SHORT, strategy.short)):
            if side is not None and side.enabled:
                rules += strategy_class(kind)(direction, dict(side.params)).describe()
    if settings.rank_signals:
        rules.append("When several stocks signal on the same day, the strongest one is taken first.")
    if settings.market_filter.enabled:
        rules.append(f"Buys only while {settings.universe.market_symbol} is above its "
                     f"{settings.market_filter.trend_days}-day average.")
    symbols, risk, costs = settings.universe.symbols, settings.risk, settings.costs.active
    shown = ", ".join(symbols[:6]) + (f" and {len(symbols) - 6} more" if len(symbols) > 6 else "")
    cost_parts = [f"spread and slippage {2 * (costs.half_spread_bps + costs.slippage_bps):g} bps per round trip"]
    if costs.fx_fee_bps_notional:
        cost_parts.append(f"currency fee {costs.fx_fee_bps_notional / 100:g}% each way")
    if costs.fx_fee_pct_of_result:
        cost_parts.append(f"currency fee {costs.fx_fee_pct_of_result:g}% of each result")
    facts = [
        ("Stocks", f"{len(symbols)}: {shown}"),
        ("Risk per trade", f"{risk.risk_per_trade_pct:g}% of the account"),
        ("Positions", f"at most {risk.max_open_positions}, each at most {risk.max_position_pct:g}% of the account"),
        ("Borrowed money", "none" if risk.max_leverage <= 1 else f"up to {risk.max_leverage:g} times the account"),
        ("Holding time", "days to weeks" if settings.session.hold_overnight else "closed before the end of each day"),
        ("Daily loss limit", f"{risk.max_daily_loss_pct:g}% of the account, then no new trades that day"),
        ("Costs assumed", f"{settings.costs.profile}: " + ", ".join(cost_parts)),
    ]
    return {"name": name or "intraday", "rules": rules, "facts": facts}


@lru_cache(maxsize=64)
def _hold_return_pct(path: str, timezone: str, first: str, last: str) -> float | None:
    """What buying the market symbol on `first` and holding to `last` returned, in percent."""
    from bot.data.store import load_bars

    file = Path(path)
    if not file.exists():
        return None
    bars = load_bars(file)
    dates = bars.index.tz_convert(timezone).strftime("%Y-%m-%d")
    window = bars[(dates >= first) & (dates <= last)]
    if window.empty:
        return None
    return float(window["close"].iloc[-1] / window["open"].iloc[0] - 1) * 100


def _metrics(text: str | None) -> dict:
    metrics = json.loads(text) if text else {}
    return {key: _clean(metrics.get(key)) for key in SHOWN_METRICS}


def _evidence(db, cfg: Config, system: str, root: Path) -> list[dict]:
    """The two tests that justify the active system, if they have been run."""
    from bot.data.store import bars_file

    settings = cfg.settings
    market = bars_file(root, settings.data, settings.universe.market_symbol)
    out = []
    for kind, title, note in EVIDENCE:
        label = f"{system} {kind}: both / {settings.costs.profile}"
        row = db.execute("SELECT id, metrics_json FROM runs WHERE label = ? ORDER BY id DESC LIMIT 1", (label,)).fetchone()
        if row is None:
            continue
        first, last, days = db.execute("SELECT min(date), max(date), count(*) FROM equity WHERE run_id = ?", (row["id"],)).fetchone()
        if not days:
            continue
        out.append({
            "title": title, "note": note, "run_id": row["id"], "first": first, "last": last, "days": days,
            "market_symbol": settings.universe.market_symbol,
            "market_return_pct": _hold_return_pct(str(market), settings.session.timezone, first, last),
            **_metrics(row["metrics_json"]),
        })
    return out


def _run_detail(db, run_id: int) -> dict | None:
    row = db.execute("SELECT id, mode, label, started_at, metrics_json FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    equity = [[date, value] for date, value in db.execute("SELECT date, equity FROM equity WHERE run_id = ? ORDER BY date", (run_id,))]
    trades = [dict(t) for t in db.execute(
        "SELECT symbol, direction, strategy, substr(entry_ts, 1, 10) AS entry_date, date AS exit_date, qty,"
        " entry_price, exit_price, net, exit_reason FROM trades WHERE run_id = ? ORDER BY id DESC LIMIT 50", (run_id,))]
    count = db.execute("SELECT count(*) FROM trades WHERE run_id = ?", (run_id,)).fetchone()[0]
    # The metrics carry a "trades" count; the list of trades below deliberately replaces it.
    return {**_metrics(row["metrics_json"]), "id": row["id"], "mode": row["mode"], "label": row["label"],
            "started_at": row["started_at"], "equity": equity, "trades": trades, "trade_count": count}


def build_state(root: Path = ROOT, run_id: int | None = None) -> dict:
    base = load_config(root)
    settings = base.settings
    system = settings.active_system
    cfg = load_config(root, system) if system else base
    db = connect(root / settings.db_path)
    try:
        runs = [{"id": r["id"], "mode": r["mode"], "label": r["label"], "started_at": r["started_at"]}
                for r in db.execute("SELECT id, mode, label, started_at FROM runs ORDER BY id DESC LIMIT 20")]
        evidence = _evidence(db, cfg, system or "intraday", root)
        chosen = run_id or (evidence[0]["run_id"] if evidence else runs[0]["id"] if runs else None)
        run = _run_detail(db, chosen) if chosen else None
    finally:
        db.close()
    return {
        "mode": settings.mode,
        "kill_switch": (root / settings.risk.kill_switch_file).exists(),
        "start_equity": cfg.settings.account.starting_equity,
        "system": describe_system(cfg, system),
        "evidence": evidence,
        "runs": runs,
        "run": run,
        "positions": [],  # filled once the bot trades a practice or real account
    }
