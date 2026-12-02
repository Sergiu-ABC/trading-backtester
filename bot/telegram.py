"""Telegram messages to the owner's phone. `python -m bot.telegram` links the bot to your chat.

The token (TELEGRAM_BOT_TOKEN) and your chat id (TELEGRAM_CHAT_ID) live in .env.
Only that one chat id is ever written to or listened to.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

from bot.config import ROOT


class TelegramError(RuntimeError):
    pass


def _call(method: str, _timeout: float = 20, **params):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise TelegramError("TELEGRAM_BOT_TOKEN is not set in .env")
    data = urllib.parse.urlencode(params).encode() if params else None
    try:
        with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/{method}", data=data, timeout=_timeout) as reply:
            body = json.load(reply)
    except urllib.error.HTTPError as error:
        # Never echo the URL: it contains the token.
        raise TelegramError(f"Telegram refused the request ({error.code}). Check the token in .env.") from None
    except urllib.error.URLError as error:
        raise TelegramError(f"Could not reach Telegram: {error.reason}") from None
    except (OSError, ValueError) as error:  # connection dropped or timed out mid-reply
        raise TelegramError(f"Could not reach Telegram: {type(error).__name__}") from None
    if not body.get("ok"):
        raise TelegramError(f"Telegram error: {body.get('description', 'unknown')}")
    return body["result"]


def send(text: str) -> None:
    """Send a message to the owner. Raises TelegramError if Telegram is not set up."""
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not chat_id:
        raise TelegramError("TELEGRAM_CHAT_ID is not set. Run `python -m bot.telegram` once to link your chat.")
    _call("sendMessage", chat_id=chat_id, text=text)


def setup() -> None:
    """Check the token, find the owner's chat from their first message, save it, send a test."""
    env_file = ROOT / ".env"
    load_dotenv(env_file)
    me = _call("getMe")
    print(f"Token works. Bot: @{me['username']}")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not chat_id:
        chats = {}
        for update in _call("getUpdates"):
            chat = update.get("message", {}).get("chat")
            if chat and chat.get("type") == "private":
                chats[chat["id"]] = chat.get("first_name", "")
        if not chats:
            print(f"No message found yet. Open @{me['username']} in Telegram, press Start, then run this again.")
            return
        if len(chats) > 1:
            print("More than one person has written to this bot, so I will not guess which chat is yours.")
            print("Add TELEGRAM_CHAT_ID=<your id> to .env by hand. Chats seen:", ", ".join(map(str, chats)))
            return
        chat_id = str(next(iter(chats)))
        with env_file.open("a", encoding="utf-8") as handle:
            handle.write(f"\nTELEGRAM_CHAT_ID={chat_id}\n")
        os.environ["TELEGRAM_CHAT_ID"] = chat_id
        print("Linked to your chat and saved TELEGRAM_CHAT_ID in .env.")
    send("Your trading bot is connected. Updates will arrive here.")
    print("Test message sent.")


def notify(text: str) -> bool:
    """Send an update if Telegram is set up. Never raises, so it cannot break trading code."""
    load_dotenv(ROOT / ".env")
    try:
        send(text)
        return True
    except TelegramError:
        return False


HELP = (
    "Commands:\n"
    "/status - is the bot allowed to trade, and its latest run\n"
    "/today (or /azi) - today's trades\n"
    "/runs - the latest runs and their scores\n"
    "/stop - kill switch ON: no new trades\n"
    "/resume - kill switch OFF"
)


def _money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


def _run_line(row) -> str:
    m = json.loads(row["metrics_json"]) if row["metrics_json"] else {}
    return (f"#{row['id']} {row['mode']} \"{row['label']}\" {row['started_at'][:16].replace('T', ' ')} UTC: "
            f"{m.get('trades', 0)} trades, net {_money(m.get('net', 0.0))}, score {m.get('score', 0.0):.2f}")


def answer(text: str, root=ROOT, today: str | None = None) -> str:
    """Reply to one command. Reads the journal and the kill switch; it cannot trade or change rules."""
    from datetime import datetime

    from bot.config import load_config
    from bot.memory.db import connect

    command = text.strip().split()[0].split("@")[0].lower() if text.strip() else ""
    settings = load_config(root).settings
    kill = root / settings.risk.kill_switch_file
    if command == "/stop":
        kill.parent.mkdir(parents=True, exist_ok=True)
        kill.write_text("stopped from Telegram\n", encoding="utf-8")
        return "Kill switch is ON. The bot will open no new trades. Send /resume to turn it off."
    if command == "/resume":
        kill.unlink(missing_ok=True)
        return "Kill switch is OFF."
    if command not in ("/status", "/today", "/azi", "/runs"):
        return HELP

    db = connect(root / settings.db_path)
    try:
        if command == "/runs":
            rows = db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 6").fetchall()
            return "Latest runs:\n" + "\n".join(_run_line(r) for r in rows) if rows else "No runs recorded yet."
        if command == "/status":
            last = db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            return (f"Mode: {settings.mode}\nKill switch: {'ON' if kill.exists() else 'off'}\n"
                    f"Latest run: {_run_line(last) if last else 'none yet'}")
        today = today or datetime.now().strftime("%Y-%m-%d")
        rows = db.execute(
            "SELECT t.* FROM trades t JOIN runs r ON r.id = t.run_id"
            " WHERE r.mode IN ('paper', 'live') AND t.date = ? ORDER BY t.id", (today,)).fetchall()
        if not rows:
            return f"No paper or live trades on {today}. The bot has only run backtests so far; try /runs."
        lines = [f"{'LONG' if r['direction'] > 0 else 'SHORT'} {r['symbol']} x{r['qty']:g} ({r['strategy']}): "
                 f"{_money(r['net'])}, ended by {r['exit_reason']}" for r in rows]
        return f"{today}: {len(rows)} trades, net {_money(sum(r['net'] for r in rows))}\n" + "\n".join(lines)
    finally:
        db.close()


def listen() -> None:
    """Answer the owner's commands until stopped (Ctrl+C). Messages from anyone else are ignored."""
    load_dotenv(ROOT / ".env")
    owner = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not owner:
        raise TelegramError("TELEGRAM_CHAT_ID is not set. Run `python -m bot.telegram` once to link your chat.")
    pending = _call("getUpdates", offset=-1)  # skip anything sent while the listener was off
    offset = pending[-1]["update_id"] + 1 if pending else 0
    print("Listening for Telegram commands. Press Ctrl+C to stop.")
    while True:
        try:
            updates = _call("getUpdates", _timeout=45, offset=offset, timeout=30)
        except TelegramError as error:
            print(error)
            import time

            time.sleep(10)
            continue
        for update in updates:
            offset = update["update_id"] + 1
            message = update.get("message") or {}
            if str(message.get("chat", {}).get("id")) != owner or "text" not in message:
                continue
            try:
                reply = answer(message["text"])
            except Exception as error:  # a bad query must not kill the listener
                reply = f"Something went wrong answering that: {type(error).__name__}"
            try:
                _call("sendMessage", chat_id=owner, text=reply)
            except TelegramError as error:
                print(error)


if __name__ == "__main__":
    import sys

    try:
        listen() if sys.argv[1:] == ["listen"] else setup()
    except TelegramError as error:
        print(error)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("Stopped.")
