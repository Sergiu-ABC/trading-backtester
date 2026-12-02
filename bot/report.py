"""Writes a self-contained HTML backtest report: long vs short vs both, per cost profile."""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from html import escape
from math import ceil, floor, log10
from pathlib import Path

from bot.backtest import BacktestResult
from bot.broker.base import ClosedTrade

SIDES = [("long", "Long only", "s1"), ("short", "Short only", "s2"), ("both", "Long + short", "s3")]
SIDE_NAMES = {key: name for key, name, _ in SIDES}

CSS = """
:root { color-scheme: light; --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10); --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec;
  --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; } }
* { box-sizing: border-box; }
body { margin:0; padding:24px 16px 48px; background:var(--page); color:var(--ink);
  font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:980px; margin:0 auto; }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:17px; margin:32px 0 8px; }
p { margin:6px 0; color:var(--ink2); } .meta { color:var(--muted); font-size:13px; }
.notice { border:1px solid var(--border); border-left:4px solid var(--ink); background:var(--surface);
  padding:10px 14px; border-radius:6px; margin:16px 0; color:var(--ink); }
.card { background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:14px; margin:10px 0; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }
th, td { padding:6px 10px; text-align:right; white-space:nowrap; border-bottom:1px solid var(--grid); }
th { color:var(--ink2); font-weight:600; } th:first-child, td:first-child { text-align:left; }
td.text, th.text { text-align:left; white-space:normal; }
tr.group td { border-top:2px solid var(--axis); }
.legend { display:flex; gap:16px; flex-wrap:wrap; font-size:13px; color:var(--ink2); margin:0 0 6px; }
.key { display:inline-block; width:14px; height:2px; vertical-align:middle; margin-right:6px; border-radius:1px; }
figure { margin:0; position:relative; } figcaption { font-weight:600; margin-bottom:4px; }
svg { display:block; width:100%; height:auto; } svg text { fill:var(--muted); font-size:11px; }
.line { fill:none; stroke-width:2; stroke-linejoin:round; stroke-linecap:round; }
.tip { position:absolute; pointer-events:none; display:none; background:var(--surface); border:1px solid var(--border);
  border-radius:6px; padding:6px 9px; font-size:12px; color:var(--ink); box-shadow:0 2px 8px rgba(0,0,0,.12);
  white-space:nowrap; font-variant-numeric:tabular-nums; }
.tip b { display:block; margin-bottom:2px; } .tip span { color:var(--ink2); }
"""

JS = """
document.querySelectorAll('figure[data-chart]').forEach(fig => {
  const d = JSON.parse(fig.querySelector('script').textContent);
  const svg = fig.querySelector('svg'), tip = fig.querySelector('.tip');
  const cross = svg.querySelector('.cross'), dots = svg.querySelectorAll('.dot');
  const n = d.dates.length, money = v => (v < 0 ? '-$' : '$') + Math.abs(Math.round(v)).toLocaleString('en-US');
  const move = e => {
    const box = svg.getBoundingClientRect(), x = (e.clientX - box.left) / box.width * d.w;
    const i = Math.max(0, Math.min(n - 1, Math.round((x - d.x0) / (d.x1 - d.x0) * (n - 1))));
    const px = n > 1 ? d.x0 + (d.x1 - d.x0) * i / (n - 1) : d.x0;
    cross.setAttribute('x1', px); cross.setAttribute('x2', px); cross.style.display = 'block';
    let html = '<b>' + d.dates[i] + '</b>';
    d.series.forEach((s, k) => {
      const py = d.y1 - (s.values[i] - d.lo) / (d.hi - d.lo) * (d.y1 - d.y0);
      dots[k].setAttribute('cx', px); dots[k].setAttribute('cy', py); dots[k].style.display = 'block';
      html += '<div><i class="key" style="background:var(--' + s.color + ')"></i><span>' + s.name + '</span> ' + money(s.values[i]) + '</div>';
    });
    tip.innerHTML = html; tip.style.display = 'block';
    const left = px / d.w * box.width, flip = left > box.width / 2;
    tip.style.left = (flip ? left - tip.offsetWidth - 12 : left + 12) + 'px'; tip.style.top = '36px';
  };
  const hide = () => { cross.style.display = 'none'; tip.style.display = 'none'; dots.forEach(c => c.style.display = 'none'); };
  svg.addEventListener('pointermove', move); svg.addEventListener('pointerleave', hide);
});
"""


def _money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


def _ticks(low: float, high: float, count: int = 4) -> list[float]:
    raw = (high - low) / count or 1.0
    magnitude = 10 ** floor(log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    value, out = ceil(low / step) * step, []
    while value <= high + 1e-9:
        out.append(value)
        value += step
    return out


def _chart(title: str, dates: list[str], series: list[tuple[str, str, list[float]]], start_equity: float) -> str:
    """Account value over time, one line per (name, colour, values) series."""
    width, height, x0, x1, y0, y1 = 720, 280, 60, 704, 14, 248
    if not dates:
        return f"<div class='card'><figcaption>{escape(title)}</figcaption><p>No sessions in this test.</p></div>"
    values = [v for _, _, vs in series for v in vs] + [start_equity]
    low, high = min(values), max(values)
    pad = (high - low) * 0.06 or start_equity * 0.01
    low, high = low - pad, high + pad
    n = len(dates)

    def px(i: int) -> float:
        return x0 + (x1 - x0) * i / (n - 1) if n > 1 else x0

    def py(v: float) -> float:
        return y1 - (v - low) / (high - low) * (y1 - y0)

    compact = high >= 10_000
    parts = [f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{escape(title)}'>"]
    for tick in _ticks(low, high):
        label = f"${tick / 1000:g}K" if compact else f"${tick:,.0f}"
        parts.append(f"<line x1='{x0}' x2='{x1}' y1='{py(tick):.1f}' y2='{py(tick):.1f}' stroke='var(--grid)'/>")
        parts.append(f"<text x='{x0 - 8}' y='{py(tick) + 4:.1f}' text-anchor='end'>{label}</text>")
    base = py(start_equity)
    parts.append(f"<line x1='{x0}' x2='{x1}' y1='{base:.1f}' y2='{base:.1f}' stroke='var(--axis)'/>")
    parts.append(f"<text x='{x1}' y='{base - 5:.1f}' text-anchor='end'>starting balance</text>")
    for i in sorted({round(k * (n - 1) / 4) for k in range(5)}):
        anchor = "start" if i == 0 else "end" if i == n - 1 else "middle"
        parts.append(f"<text x='{px(i):.1f}' y='{height - 10}' text-anchor='{anchor}'>{dates[i]}</text>")
    for _, color, vs in series:
        points = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vs))
        parts.append(f"<polyline class='line' stroke='var(--{color})' points='{points}'/>")
        parts.append(f"<circle cx='{px(n - 1):.1f}' cy='{py(vs[-1]):.1f}' r='4' fill='var(--{color})' "
                     "stroke='var(--surface)' stroke-width='2'/>")
    parts.append(f"<line class='cross' y1='{y0}' y2='{y1}' stroke='var(--axis)' style='display:none'/>")
    for _, color, _ in series:
        parts.append(f"<circle class='dot' r='4' fill='var(--{color})' stroke='var(--surface)' stroke-width='2' "
                     "style='display:none'/>")
    parts.append("</svg>")

    legend = "".join(f"<span><i class='key' style='background:var(--{c})'></i>{escape(name)}</span>" for name, c, _ in series)
    data = {"w": width, "x0": x0, "x1": x1, "y0": y0, "y1": y1, "lo": low, "hi": high, "dates": dates,
            "series": [{"name": name, "color": c, "values": [round(v, 2) for v in vs]} for name, c, vs in series]}
    payload = json.dumps(data).replace("</", "<\\/")
    return (f"<div class='card'><figure data-chart><figcaption>{escape(title)}</figcaption>"
            f"<div class='legend'>{legend}</div>{''.join(parts)}<div class='tip'></div>"
            f"<script type='application/json'>{payload}</script></figure></div>")


def _comparison_table(rows_in: list[tuple[str, str, dict]], second_column: str = "Side") -> str:
    """Rows are (cost profile, name, metrics)."""
    head = (f"<tr><th>Costs</th><th>{second_column}</th><th>Trades</th><th>Win rate</th><th>Before costs</th><th>Costs paid</th>"
            "<th>Net profit</th><th>Return</th><th>Avg R</th><th>Profit factor</th><th>Max drawdown</th>"
            "<th>Score</th><th>Above zero?</th><th class='text'>Goal met</th></tr>")
    rows, previous = [], None
    for profile, name, m in rows_in:
        factor = "n/a" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}"
        goal = "Yes" if m["goal_met"] else "No: " + "; ".join(m["goal_broken"])
        chance = "n/a" if m.get("above_zero_pct") is None else f"{m['above_zero_pct']:.0f}%"
        group = " class='group'" if previous not in (None, profile) else ""
        previous = profile
        rows.append(
            f"<tr{group}><td>{escape(profile)}</td><td>{escape(name)}</td><td>{m['trades']}</td>"
            f"<td>{m['win_rate_pct']:.1f}%</td><td>{_money(m['gross'])}</td><td>{_money(m['costs'])}</td>"
            f"<td>{_money(m['net'])}</td><td>{m['return_pct']:+.1f}%</td><td>{m['avg_r']:+.2f}</td><td>{factor}</td>"
            f"<td>{m['max_drawdown_pct']:.1f}%</td><td>{m['score']:.2f}</td><td>{chance}</td>"
            f"<td class='text'>{escape(goal)}</td></tr>"
        )
    return f"<div class='card scroll'><table>{head}{''.join(rows)}</table></div>"


def _time_bucket(trade: ClosedTrade) -> str:
    minute = trade.entry_minute
    if minute < 30:
        return "1. First 30 minutes"
    if minute < 90:
        return "2. 30 to 90 minutes"
    if minute < 240:
        return "3. 90 to 240 minutes"
    return "4. After 240 minutes"


def _hold_bucket(trade: ClosedTrade) -> str:
    nights = trade.nights_held
    if nights == 0:
        return "1. Same day"
    if nights <= 3:
        return "2. 1 to 3 nights"
    if nights <= 10:
        return "3. 4 to 10 nights"
    return "4. More than 10 nights"


def _breakdown(title: str, trades: list[ClosedTrade], key) -> str:
    groups: dict[str, list[ClosedTrade]] = defaultdict(list)
    for trade in trades:
        groups[key(trade)].append(trade)
    rows = []
    for name in sorted(groups):
        group = groups[name]
        wins = sum(1 for t in group if t.net > 0)
        net = sum(t.net for t in group)
        rows.append(
            f"<tr><td>{escape(str(name))}</td><td>{len(group)}</td><td>{wins / len(group) * 100:.1f}%</td>"
            f"<td>{_money(net)}</td><td>{_money(net / len(group))}</td>"
            f"<td>{sum(t.r_multiple for t in group) / len(group):+.2f}</td></tr>"
        )
    head = f"<tr><th>{escape(title)}</th><th>Trades</th><th>Win rate</th><th>Net profit</th><th>Per trade</th><th>Avg R</th></tr>"
    body = "".join(rows) or "<tr><td colspan='6'>No trades.</td></tr>"
    return f"<div class='card scroll'><table>{head}{body}</table></div>"


def _yardstick(benchmarks: dict[str, dict] | None) -> str:
    """One sentence comparing against simply buying and holding over the same days."""
    if not benchmarks:
        return ""
    parts = [f"{escape(name)} returned <b>{b['return_pct']:+.1f}%</b> (largest fall {b['max_drawdown_pct']:.1f}%)"
             for name, b in benchmarks.items()]
    return ("<p><b>Yardstick, no trading at all:</b> over the same days, buying at the start and holding, with no "
            f"costs: {'; '.join(parts)}. A trading system on these stocks has to be judged against that.</p>")


TUNING_VARIANTS = [
    ("original", "Original rules", "s1"),
    ("tuned", "Re-tuned", "s2"),
    ("benched", "Re-tuned, losing sides off", "s3"),
]


def _number(value: float) -> str:
    return f"{value:g}"


def _tuner_activity(study) -> str:
    """Per strategy side: how often a re-tune was adopted, how often it was switched off, what changed."""
    rows, previous = [], None
    for (profile, unit), steps in sorted(study.chains.items(), key=lambda item: (item[0][0], item[0][1].name)):
        first, final = steps[0].before, steps[-1].after
        changes = ", ".join(
            f"{name} {_number(first[name])} to {_number(final[name])}" for name in first if first[name] != final[name]
        ) or "none"
        group = " class='group'" if previous not in (None, profile) else ""
        previous = profile
        rows.append(
            f"<tr{group}><td>{escape(profile)}</td><td>{escape(unit.name)}</td>"
            f"<td>{sum(s.adopted for s in steps)} of {len(steps)}</td>"
            f"<td>{sum(not s.active for s in steps)} of {len(steps)}</td><td class='text'>{escape(changes)}</td></tr>"
        )
    head = ("<tr><th>Costs</th><th>Strategy side</th><th>Re-tunes adopted</th><th>Periods switched off</th>"
            "<th class='text'>Parameters, start to end</th></tr>")
    return f"<div class='card scroll'><table>{head}{''.join(rows)}</table></div>"


def write_tuning_report(path: Path, study, *, symbols: list[str], start_equity: float, tuning, synthetic: bool,
                        benchmarks: dict[str, dict] | None = None) -> Path:
    dates = study.dates
    period = f"{dates[0]} to {dates[-1]} ({len(dates)} trading days)" if dates else "no data"
    table_rows = [
        (profile, name, results[key].metrics)
        for profile, results in study.variants.items()
        for key, name, _ in TUNING_VARIANTS
    ]
    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Tuning report</title><style>{CSS}</style></head><body><main>",
        "<h1>Re-tuning report</h1>",
        f"<p class='meta'>Unseen period: {escape(period)} · {escape(', '.join(symbols))} · starting balance "
        f"{_money(start_equity)} · written {datetime.now():%Y-%m-%d %H:%M}</p>",
    ]
    if synthetic:
        html.append("<div class='notice'><b>Made-up test data.</b> This run used randomly generated prices to check "
                    "that the tuner works. The numbers say nothing about real markets.</div>")
    html += [
        "<h2>Did re-tuning help on days it had not seen?</h2>",
        f"<p>Every {tuning.step_days} trading days the tuner searched parameters on the {tuning.train_days} days before, "
        f"checked its best candidate on the next {tuning.validate_days} days, and adopted it only if it beat the rules "
        f"in force by {tuning.min_improvement:g} score points. The results below come only from the days <b>after</b> "
        "each re-tune, which the tuner had never seen.</p>"
        "<p><b>Original rules</b>: the parameters in your config, never changed. <b>Re-tuned</b>: the tuner's "
        "parameters. <b>Re-tuned, losing sides off</b>: as re-tuned, but a strategy side that lost on the check days "
        "is switched off until the next re-tune.</p>",
        _comparison_table(table_rows, "Rules"),
        _yardstick(benchmarks),
        "<h2>Account value over the unseen period</h2>",
    ]
    for profile, results in study.variants.items():
        series = [(name, color, [equity for _, equity in results[key].daily]) for key, name, color in TUNING_VARIANTS]
        html.append(_chart(f"Cost model: {profile}", dates, series, start_equity))
    html += [
        "<h2>What the tuner did</h2>",
        _tuner_activity(study),
        f"<script>{JS}</script></main></body></html>",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(html), encoding="utf-8")
    return path


def write_report(
    path: Path,
    results: list[BacktestResult],
    *,
    symbols: list[str],
    start_equity: float,
    active_profile: str,
    synthetic: bool,
    benchmarks: dict[str, dict] | None = None,
) -> Path:
    by_profile: dict[str, dict[str, BacktestResult]] = defaultdict(dict)
    for r in results:
        by_profile[r.cost_profile][r.side] = r
    dates = results[0].dates
    period = f"{dates[0]} to {dates[-1]} ({len(dates)} trading days)" if dates else "no data"
    focus = by_profile[active_profile].get("both") or results[-1]

    html = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>Backtest report</title><style>{CSS}</style></head><body><main>",
        "<h1>Backtest report</h1>",
        f"<p class='meta'>{escape(period)} · {escape(', '.join(symbols))} · starting balance {_money(start_equity)} · "
        f"written {datetime.now():%Y-%m-%d %H:%M}</p>",
    ]
    if synthetic:
        html.append("<div class='notice'><b>Made-up test data.</b> This run used randomly generated prices to check "
                    "that the bot works. The numbers say nothing about real markets.</div>")
    html += [
        "<h2>Long, short and both, under each cost model</h2>",
        "<p>Each row is a separate test of the same rules over the same period. "
        "<b>Avg R</b> is the average result per trade in units of the amount risked. "
        "<b>Score</b> is the goal from your settings: profit after costs relative to how much daily results swing; "
        "a positive score that breaks a goal condition is set to 0. <b>Above zero?</b> is the chance that the true "
        "result of that row is above zero, judging that one test alone. It does not allow for how many variants were "
        "tried; the <code>bot significance</code> command does.</p>",
        _comparison_table([(r.cost_profile, SIDE_NAMES[r.side], r.metrics) for r in results]),
        _yardstick(benchmarks),
        "<h2>Account value over time</h2>",
    ]
    for profile, sides in by_profile.items():
        series = [(name, color, [equity for _, equity in sides[key].daily]) for key, name, color in SIDES if key in sides]
        html.append(_chart(f"Cost model: {profile}", dates, series, start_equity))
    html += [
        f"<h2>Where the results came from ({escape(SIDE_NAMES[focus.side])}, {escape(focus.cost_profile)} costs)</h2>",
        _breakdown("Strategy", focus.trades, lambda t: t.strategy),
        _breakdown("Time held", focus.trades, _hold_bucket) if any(t.nights_held for t in focus.trades)
        else _breakdown("Time of entry", focus.trades, _time_bucket),
        _breakdown("How the trade ended", focus.trades, lambda t: t.exit_reason),
        _breakdown("Stock", focus.trades, lambda t: t.symbol),
        f"<script>{JS}</script></main></body></html>",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(html), encoding="utf-8")
    return path
