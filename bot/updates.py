"""The bot's updates feed: one timeline shown in the dashboard chat and mirrored to Telegram."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from bot.config import ROOT, load_config
from bot.memory.db import connect


def _db(root: Path):
    return connect(root / load_config(root).settings.db_path)


def post(text: str, kind: str = "update", root: Path = ROOT, telegram: bool = True) -> dict:
    """Add a line to the feed. Bot updates also go to the owner's Telegram when it is set up;
    that never happens for another project folder (tests) or for chat messages."""
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    db = _db(root)
    try:
        cursor = db.execute("INSERT INTO updates (ts, kind, text) VALUES (?, ?, ?)", (stamp, kind, text))
        db.commit()
        row = {"id": cursor.lastrowid, "ts": stamp, "kind": kind, "text": text}
    finally:
        db.close()
    if telegram and kind == "update" and root == ROOT:
        from bot.telegram import notify

        notify(text)
    return row


def recent(root: Path = ROOT, after: int = 0, limit: int = 200) -> list[dict]:
    """Feed lines with id above `after`, oldest first (at most the latest `limit`)."""
    db = _db(root)
    try:
        rows = db.execute(
            "SELECT id, ts, kind, text FROM (SELECT * FROM updates WHERE id > ? ORDER BY id DESC LIMIT ?) ORDER BY id",
            (after, limit),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        db.close()


def chat(text: str, root: Path = ROOT) -> list[dict]:
    """The owner typed something in the dashboard: record it, answer it, record the answer."""
    from bot.telegram import answer

    asked = post(text, "you", root, telegram=False)
    try:
        reply = answer(text, root)
    except Exception as error:  # a bad query must not break the chat
        reply = f"Something went wrong answering that: {type(error).__name__}"
    return [asked, post(reply, "reply", root, telegram=False)]
