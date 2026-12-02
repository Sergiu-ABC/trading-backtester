"""The Telegram command replies, tested against a temporary project folder (no network)."""
import shutil

from bot.backtest import run_backtest
from bot.config import ROOT
from bot.memory.journal import Journal
from bot.telegram import answer


def _project(tmp_path):
    shutil.copytree(ROOT / "config", tmp_path / "config")
    return tmp_path


def test_help_and_empty_journal(tmp_path):
    root = _project(tmp_path)
    assert "/status" in answer("hello", root)
    assert answer("/runs", root) == "No runs recorded yet."
    assert "none yet" in answer("/status", root)
    assert "No paper or live trades" in answer("/azi", root)


def test_stop_and_resume_drive_the_kill_switch(tmp_path):
    root = _project(tmp_path)
    assert "ON" in answer("/stop", root)
    assert (root / "data" / "STOP").exists()
    assert "Kill switch: ON" in answer("/status@tradinglebot", root)
    assert "OFF" in answer("/resume", root)
    assert not (root / "data" / "STOP").exists()


def test_runs_and_today_read_the_journal(tmp_path, cfg, frame):
    root = _project(tmp_path)
    journal = Journal(root / "data" / "bot.db")
    result = run_backtest(cfg, frame, journal=journal, label="unit test")
    journal.db.execute("UPDATE runs SET mode = 'paper'")
    journal.close()
    assert f"{len(result.trades)} trades" in answer("/runs", root)
    day = result.trades[0].date
    count = sum(1 for t in result.trades if t.date == day)
    assert answer("/today", root, today=day).startswith(f"{day}: {count} trades")
