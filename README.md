# Trading Research Backtester

A Python framework for testing rule-based strategies on US stocks honestly: after costs, against buy-and-hold over the same days, and with a correction for how many ideas were tried before one looked good.

## What it does

- **Event-driven engine** (`bot/engine.py`) shared by backtests and, later, live trading, so a strategy runs the same code path in both.
- **Simulated broker with costs** (`bot/broker/sim.py`): spread, commission, slippage and currency-conversion fees, configurable per cost profile.
- **Risk limits and a kill switch** (`bot/risk.py`): risk per trade, largest position, no leverage, `bot stop` / `bot resume`.
- **Walk-forward tuner** (`bot/learning/tuner.py`) built on Optuna, scoring each parameter set on data it was not tuned on.
- **Luck test** (`bot/learning/significance.py`): estimates how likely the best rule is to beat chance, counting every rule variant written in the config, switched on or off.
- **SQLite journal, HTML reports and a local dashboard** (`bot ui`), with an updates feed that can be mirrored to Telegram.
- **Broker connection restricted to a practice account** (`bot/broker/trading212.py`): it refuses every address except the practice one, and its order code has only run against a fake HTTP layer in the tests.

## Results so far

Daily bars, 93 large US stocks, long only, from a $10,000 account, after costs:

| Test | Result |
|---|---|
| Intraday system (opening-range breakout, VWAP reversion) | Loses after costs; rejected |
| `swing_breakout` (close above the 50-day high, exit below the 20-day low, 3 ATR stop), nine years | +117% in total, largest fall 18% |
| Same rule, held-out final year (2025-11-13 to 2026-11-11) | +8.0%, 76 trades, largest fall 7.4%, against +12.9% for holding SPY |
| Chance the edge is more than luck, corrected for 34 variants tried | about 64% |

The held-out year underperformed buy-and-hold. The project's value is the testing method, not a winning strategy.

## Run it

Requires Python 3.11+.

```
python -m venv .venv
.venv/Scripts/pip install -e .[dev]
.venv/Scripts/python -m pytest -q
.venv/Scripts/bot backtest --system swing
.venv/Scripts/bot significance --system swing
.venv/Scripts/bot tune --system swing
.venv/Scripts/bot ui        # dashboard on http://127.0.0.1:8765
```

Market data comes from Alpaca: copy `.env.example` to `.env` and add free paper-trading keys. Price data, reports and `.env` stay out of git.

## Layout

- `bot/strategy/`: one file per rule; `config/swing/strategies.yaml` switches them on or off, each with its reason.
- `bot/learning/`: goal score, tuner and luck test.
- `config/settings.yaml`: account, costs, risk limits and goal.
- `tests/`: 115 tests; they build their own config, so editing `config/` does not break them.
