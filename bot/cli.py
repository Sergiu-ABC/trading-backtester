"""Command line: `bot fetch`, `bot backtest`, `bot runs`, `bot account`, `bot stop`, `bot resume`."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Optional

import typer
from dotenv import load_dotenv

from bot.config import ROOT, load_config

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Adaptive intraday trading bot.")


def _all_symbols(cfg) -> list[str]:
    universe = cfg.settings.universe
    return list(dict.fromkeys([universe.market_symbol, *universe.symbols]))


SYSTEM = typer.Option(None, help="Config set under config/<name>, for example: swing. Default: intraday.")
FILTER = typer.Option(None, "--filter/--no-filter", help="Force the market filter on or off for this run.")


def _config(system: Optional[str], market_filter: Optional[bool] = None):
    try:
        cfg = load_config(system=system)
    except FileNotFoundError as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    if market_filter is not None:
        cfg.settings.market_filter.enabled = market_filter
    return cfg


@app.command()
def fetch(
    days: Optional[int] = typer.Option(None, help="Days of history. Default: data.history_days."),
    system: Optional[str] = SYSTEM,
):
    """Download price history from Alpaca into data/bars."""
    from bot.data.alpaca_data import MissingKeys, fetch_history
    from bot.data.store import bars_file, save_bars

    load_dotenv(ROOT / ".env")
    cfg = _config(system)
    data = cfg.settings.data
    end = datetime.now(timezone.utc) - timedelta(minutes=20)
    start = end - timedelta(days=days or data.history_days)
    for symbol in _all_symbols(cfg):
        try:
            bars = fetch_history([symbol], start, end, data.bar_minutes, data.feed, data.daily_bars)[symbol]
        except MissingKeys as error:
            typer.echo(str(error))
            raise typer.Exit(1)
        if bars.empty:
            typer.echo(f"{symbol}: no data returned")
            continue
        total = save_bars(bars_file(ROOT, data, symbol), bars)
        typer.echo(f"{symbol}: {len(bars)} bars downloaded, {total} stored")


def _benchmarks(cfg, frame, first_date: str, last_date: str) -> dict[str, dict]:
    """Buy-and-hold results over the same days, printed and put in the report as a yardstick."""
    from bot.backtest import Replay, buy_and_hold

    settings = cfg.settings
    replay = Replay(frame)
    first, last = replay.dates.index(first_date), replay.dates.index(last_date) + 1
    start = settings.account.starting_equity
    out = {"your watchlist in equal parts": buy_and_hold(replay, settings.universe.symbols, start, first, last),
           settings.universe.market_symbol: buy_and_hold(replay, [settings.universe.market_symbol], start, first, last)}
    typer.echo("")
    typer.echo("Yardstick, no trading (buy at the start and hold, no costs):")
    for name, b in out.items():
        typer.echo(f"  {name}: {b['return_pct']:+.1f}%, largest fall {b['max_drawdown_pct']:.1f}%")
    return out


def _load(cfg, synthetic: bool, days: int, start: Optional[str], end: Optional[str], final_exam: bool = False):
    """Returns (frame of bars, journal, index of the first day to trade).

    Made-up data gets no journal, to keep it out of the bot's memory. If the system locks
    away its most recent days (data.holdout_days), they are removed here, unless this is
    the final exam, which trades only those days."""
    from bot.data.store import bars_file, build_frame, load_bars
    from bot.memory.journal import Journal

    settings = cfg.settings
    daily = settings.data.daily_bars
    if synthetic:
        from bot.data.synthetic import generate

        if daily:
            days = max(days, 1500)
        bar_minutes = settings.session.length_minutes if daily else settings.data.bar_minutes
        bars = generate(_all_symbols(cfg), days, bar_minutes, settings.session)
        daily = False  # made-up daily bars are stamped at the open, like intraday ones
        journal = None
    else:
        files = {s: bars_file(ROOT, settings.data, s) for s in _all_symbols(cfg)}
        bars = {s: load_bars(path) for s, path in files.items() if path.exists()}
        missing = [s for s in settings.universe.symbols if s not in bars]
        if len(missing) == len(settings.universe.symbols):
            typer.echo("No price data found. Run `bot fetch` first (with the same --system), or add --synthetic.")
            raise typer.Exit(1)
        if missing:
            typer.echo(f"No price data for {', '.join(missing)}: left out of this run.")
            settings.universe.symbols = [s for s in settings.universe.symbols if s in bars]
        journal = Journal(ROOT / settings.db_path)
    frame = build_frame(bars, settings.session, settings.universe.market_symbol, start, end, daily=daily)
    if frame.empty:
        typer.echo("No bars in that date range.")
        raise typer.Exit(1)
    first = 0
    holdout = settings.data.holdout_days
    if holdout and not synthetic:
        dates = list(dict.fromkeys(frame["date"]))
        if len(dates) <= holdout:
            typer.echo(f"Only {len(dates)} days of data, not more than the {holdout} locked-away days.")
            raise typer.Exit(1)
        if final_exam:
            first = len(dates) - holdout
        else:
            frame = frame[frame["date"] < dates[-holdout]].reset_index(drop=True)
            typer.echo(f"The last {holdout} trading days (from {dates[-holdout]}) are locked away and not used.")
    elif final_exam:
        typer.echo("This system has no locked-away days (data.holdout_days is 0).")
        raise typer.Exit(1)
    return frame, journal, first


@app.command()
def backtest(
    synthetic: bool = typer.Option(False, help="Use made-up prices, only to check that the bot runs."),
    days: int = typer.Option(120, help="Number of made-up trading days (with --synthetic)."),
    start: Optional[str] = typer.Option(None, help="First day, YYYY-MM-DD."),
    end: Optional[str] = typer.Option(None, help="Last day, YYYY-MM-DD."),
    system: Optional[str] = SYSTEM,
    final_exam: bool = typer.Option(False, help="Trade ONLY the locked-away days. Meant to be done once, at the very end."),
    market_filter: Optional[bool] = FILTER,
):
    """Test the rules on past data: long, short and both, under each cost model."""
    from bot.backtest import run_comparison
    from bot.report import write_report

    cfg = _config(system, market_filter)
    settings = cfg.settings
    if settings.market_filter.enabled:
        typer.echo(f"Market filter ON: longs only while {settings.universe.market_symbol} is above its "
                   f"{settings.market_filter.trend_days}-day average, shorts only while below.")
    frame, journal, first = _load(cfg, synthetic, days, start, end, final_exam)
    traded = frame["date"].nunique() - first
    typer.echo(f"Replaying {traded} trading days{' (the locked-away final exam)' if final_exam else ''}...")
    test = f"{system or 'intraday'} {'final exam' if final_exam else 'backtest'}"
    results = run_comparison(cfg, frame, journal, first=first, label_prefix=f"{test}: ")
    if journal:
        journal.close()
        from bot.updates import post

        main = next(r for r in results if r.side == "both" and r.cost_profile == settings.costs.profile).metrics
        post(f"{test.capitalize()} finished over {traded} trading days: {main['trades']} trades, "
             f"result after costs {main['net']:+,.0f} USD ({main['return_pct']:+.1f}%), largest fall {main['max_drawdown_pct']:.1f}%.")

    typer.echo("")
    typer.echo(f"{'costs':<8}{'side':<8}{'trades':>7}{'win %':>8}{'net':>11}{'costs paid':>12}{'max dd %':>10}{'score':>8}  goal")
    for r in results:
        m = r.metrics
        typer.echo(
            f"{r.cost_profile:<8}{r.side:<8}{m['trades']:>7}{m['win_rate_pct']:>8.1f}{m['net']:>11,.0f}"
            f"{m['costs']:>12,.0f}{m['max_drawdown_pct']:>10.1f}{m['score']:>8.2f}  {'met' if m['goal_met'] else 'not met'}"
        )
    benchmarks = _benchmarks(cfg, frame, results[0].dates[0], results[0].dates[-1])
    kind = "synthetic" if synthetic else "final_exam" if final_exam else "backtest"
    name = f"{system or 'intraday'}_{kind}_{datetime.now():%Y%m%d_%H%M%S}.html"
    path = write_report(
        ROOT / "reports" / name,
        results,
        symbols=settings.universe.symbols,
        start_equity=settings.account.starting_equity,
        active_profile=settings.costs.profile,
        synthetic=synthetic,
        benchmarks=benchmarks,
    )
    typer.echo("")
    if synthetic:
        typer.echo("Made-up data: these numbers say nothing about real markets.")
    typer.echo(f"Report: {path}")


@app.command()
def tune(
    trials: Optional[int] = typer.Option(None, help="Parameter sets tried per re-tune. Default: tuning.trials."),
    workers: Optional[int] = typer.Option(None, help="Processes to use. Default: all but one processor."),
    synthetic: bool = typer.Option(False, help="Use made-up prices, only to check that the tuner runs."),
    days: int = typer.Option(260, help="Number of made-up trading days (with --synthetic)."),
    start: Optional[str] = typer.Option(None, help="First day, YYYY-MM-DD."),
    end: Optional[str] = typer.Option(None, help="Last day, YYYY-MM-DD."),
    system: Optional[str] = SYSTEM,
    market_filter: Optional[bool] = FILTER,
):
    """Walk-forward study: re-tune on past days, then measure the result on later, unseen days."""
    import os

    from bot.learning.tuner import VARIANTS, enabled_units, walk_forward
    from bot.report import write_tuning_report

    cfg = _config(system, market_filter)
    settings = cfg.settings
    if trials:
        settings.tuning.trials = trials
    frame, journal, _ = _load(cfg, synthetic, days, start, end)
    jobs = len(enabled_units(cfg)) * len(settings.costs.profiles)
    workers = workers or max(1, min(jobs, (os.cpu_count() or 2) - 1))
    typer.echo(f"Tuning {jobs} strategy-side and cost combinations over {frame['date'].nunique()} trading days "
               f"with {workers} processes. This can take several minutes...")
    try:
        study = walk_forward(cfg, frame, workers=workers, journal=journal, progress=typer.echo)
    except ValueError as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    if journal:
        journal.close()

    typer.echo("")
    typer.echo(f"Unseen period: {study.dates[0]} to {study.dates[-1]} ({len(study.dates)} trading days)")
    typer.echo(f"{'costs':<8}{'rules':<10}{'trades':>7}{'win %':>8}{'before costs':>14}{'net':>11}{'max dd %':>10}{'score':>8}  goal")
    for profile, results in study.variants.items():
        for name in VARIANTS:
            m = results[name].metrics
            typer.echo(
                f"{profile:<8}{name:<10}{m['trades']:>7}{m['win_rate_pct']:>8.1f}{m['gross']:>14,.0f}{m['net']:>11,.0f}"
                f"{m['max_drawdown_pct']:>10.1f}{m['score']:>8.2f}  {'met' if m['goal_met'] else 'not met'}"
            )
    benchmarks = _benchmarks(cfg, frame, study.dates[0], study.dates[-1])
    name = f"{system or 'intraday'}_{'synthetic_tuning' if synthetic else 'tuning'}_{datetime.now():%Y%m%d_%H%M%S}.html"
    path = write_tuning_report(
        ROOT / "reports" / name,
        study,
        symbols=settings.universe.symbols,
        start_equity=settings.account.starting_equity,
        tuning=settings.tuning,
        synthetic=synthetic,
        benchmarks=benchmarks,
    )
    typer.echo("")
    if synthetic:
        typer.echo("Made-up data: these numbers say nothing about real markets.")
    typer.echo(f"Report: {path}")


@app.command()
def significance(system: Optional[str] = SYSTEM):
    """Skill or luck? Re-runs every variant compared so far and corrects the best one for how many were tried."""
    from bot.backtest import Replay, run_backtest
    from bot.learning.significance import daily_returns, luck_report, variant_family

    cfg = _config(system)
    start_equity = cfg.settings.account.starting_equity
    frame, journal, _ = _load(cfg, False, 0, None, None)
    if journal:
        journal.close()  # these re-runs stay out of the bot's memory
    replay = Replay(frame)
    family = variant_family(cfg)
    typer.echo(f"Running {len(family)} variants over {len(replay.dates)} trading days ({cfg.settings.costs.profile} costs)...")
    results = []
    for name, variant, side in family:
        result = run_backtest(variant, replay, side=side)
        results.append((name, daily_returns(start_equity, result.daily)))
    report = luck_report(results)

    def pct(value) -> str:
        return "n/a" if value is None else f"{value * 100:.0f}%"

    typer.echo("")
    typer.echo(f"{'variant':<58}{'Sharpe':>8}{'above zero':>12}")
    for name, sharpe, alone in report["ranking"]:
        typer.echo(f"{name:<58}{sharpe:>8.2f}{pct(alone):>12}")
    typer.echo("")
    typer.echo(f"Best of {report['trials']} variants: {report['best']} (Sharpe {report['best_sharpe_annual']:.2f}).")
    typer.echo(f"  Judged alone, chance its true result is above zero: {pct(report['alone'])}")
    typer.echo(f"  Corrected for {report['trials']} tries, chance it beats what luck alone would show:")
    typer.echo(f"    strict (luck threshold Sharpe {report['strict_threshold_annual']:.2f}): {pct(report['strict'])}")
    typer.echo(f"    noise only (luck threshold Sharpe {report['noise_threshold_annual']:.2f}): {pct(report['noise'])}")
    typer.echo("  95% or more would be convincing. Less means it could still be luck.")


@app.command()
def runs(limit: int = typer.Option(12, help="How many recent runs to list.")):
    """List recent runs stored in the bot's memory."""
    from bot.memory.db import connect

    cfg = load_config()
    db = connect(ROOT / cfg.settings.db_path)
    rows = db.execute("SELECT id, mode, label, started_at, metrics_json FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    if not rows:
        typer.echo("No runs recorded yet.")
        return
    typer.echo(f"{'id':>4}  {'mode':<9}{'label':<18}{'started (UTC)':<21}{'trades':>7}{'net':>11}{'score':>8}")
    for row in rows:
        m = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
        typer.echo(
            f"{row['id']:>4}  {row['mode']:<9}{row['label']:<18}{row['started_at'][:19]:<21}"
            f"{m.get('trades', 0):>7}{m.get('net', 0.0):>11,.0f}{m.get('score', 0.0):>8.2f}"
        )


def _amount(value: float | None, signed: bool = False) -> str:
    return "n/a" if value is None else f"{value:+,.2f}" if signed else f"{value:,.2f}"


@app.command()
def account(
    tickers: bool = typer.Option(False, "--tickers", help="Also check that Trading 212 lists every stock the system trades."),
    system: Optional[str] = typer.Option(None, help="System whose stocks --tickers checks. Default: the active one."),
):
    """Show the Trading 212 PRACTICE account: cash and open positions. It only reads; it places no orders."""
    from bot.broker.trading212 import Trading212, Trading212Error

    load_dotenv(ROOT / ".env")
    try:
        client = Trading212.from_env()
        summary = client.account_summary()
        holdings = client.positions()
    except Trading212Error as error:
        typer.echo(str(error))
        raise typer.Exit(1)

    number = f" {summary.account_id}" if summary.account_id else ""
    typer.echo(f"Trading 212 PRACTICE account{number} (no real money). Amounts in {summary.currency}.")
    typer.echo(f"  Cash free to invest:          {_amount(summary.cash_available):>14}")
    typer.echo(f"  Cash held for waiting orders: {_amount(summary.cash_reserved):>14}")
    if summary.cash_in_pies:
        typer.echo(f"  Cash inside pies:             {_amount(summary.cash_in_pies):>14}")
    typer.echo(f"  Open positions, today's value:{_amount(summary.investments_value):>14}"
               f"   (paid {_amount(summary.investments_cost)}, result so far {_amount(summary.unrealised, True)})")
    typer.echo(f"  Total account value:          {_amount(summary.total_value):>14}")
    typer.echo(f"  Result of closed trades:      {_amount(summary.realised, True):>14}")
    typer.echo("")
    if not holdings:
        typer.echo("No open positions.")
    else:
        typer.echo(f"Open positions: {len(holdings)}")
        for h in holdings:
            typer.echo(
                f"  {h.code} ({h.name}): {h.quantity:g} shares, bought at {h.average_price:,.2f} {h.instrument_currency}, "
                f"now {h.current_price:,.2f} {h.instrument_currency}, worth {_amount(h.value)} {h.account_currency}, "
                f"result {_amount(h.unrealised, True)} {h.account_currency}"
            )
    if not tickers:
        return

    name = system or load_config().settings.active_system
    symbols = _config(name).settings.universe.symbols
    typer.echo("")
    typer.echo(f"Checking the {len(symbols)} stocks of the {name or 'intraday'} system against Trading 212's list...")
    try:
        found, problems = client.lookup(symbols, cache=ROOT / "data" / "trading212_instruments.json")
    except Trading212Error as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    typer.echo(f"  Found {len(found)} of {len(symbols)}.")
    unusual = {t: i for t, i in found.items() if i["ticker"] != f"{t.replace('.', '_')}_US_EQ"}
    if unusual:
        typer.echo("  These have a code that differs from the ticker; check that the company is the right one:")
        for ticker, instrument in unusual.items():
            typer.echo(f"    {ticker} -> {instrument['ticker']} ({instrument.get('name', '')})")
    for ticker, reason in problems.items():
        typer.echo(f"  NOT MATCHED {ticker}: {reason}")
    if problems:
        typer.echo("  The bot cannot trade the unmatched ones at Trading 212 until this is sorted out.")


@app.command()
def ui(
    port: int = typer.Option(8765, help="Port on this computer."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in your browser."),
):
    """Open the dashboard: status, the rule, test results, trades and the updates chat."""
    from bot.ui.server import serve

    try:
        serve(ROOT, port, open_browser)
    except OSError as error:
        typer.echo(f"Could not start on port {port} ({error.strerror or error}). Try another one with --port.")
        raise typer.Exit(1)


@app.command()
def stop():
    """Kill switch: while it is on, the bot opens no new trades."""
    from bot.updates import post

    path = ROOT / load_config().settings.risk.kill_switch_file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stopped\n", encoding="utf-8")
    post("Kill switch turned ON from the command line. The bot will open no new trades.")
    typer.echo(f"Kill switch is ON ({path}). Run `bot resume` to turn it off.")


@app.command()
def resume():
    """Turn the kill switch off."""
    from bot.updates import post

    path = ROOT / load_config().settings.risk.kill_switch_file
    path.unlink(missing_ok=True)
    post("Kill switch turned OFF from the command line.")
    typer.echo("Kill switch is OFF.")
