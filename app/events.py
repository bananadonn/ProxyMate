import json
import sqlite3
import uuid
from datetime import datetime, timezone

from app import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    event_id        TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,
    source          TEXT NOT NULL,
    actor_id        TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    payload_summary TEXT,
    flags           TEXT NOT NULL,
    action          TEXT NOT NULL,
    risk_score      REAL,
    request_id      TEXT,
    content         TEXT
)
"""

# Columns added after the first version of the schema; older databases get them on startup.
ADDED_COLUMNS = {"request_id": "TEXT", "content": "TEXT"}


def init_db() -> None:
    conn = sqlite3.connect(config.DB_PATH)
    try:
        conn.execute(SCHEMA)
        existing = {row[1] for row in conn.execute("PRAGMA table_info(events)")}
        for name, col_type in ADDED_COLUMNS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE events ADD COLUMN {name} {col_type}")
        conn.commit()
    finally:
        conn.close()


def list_events(limit: int = 500) -> list[dict]:
    """Most recent events first, with flags decoded back into a list."""
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()
    result = []
    for row in rows:
        event = dict(row)
        event["flags"] = json.loads(event["flags"])
        result.append(event)
    return result


def log_event(
    *,
    actor_id: str,
    event_type: str,
    payload_summary: str,
    flags: list[str],
    action: str,
    source: str = "proxy",
    request_id: str | None = None,
    content: str | None = None,
    risk_score: float | None = None,
) -> None:
    conn = sqlite3.connect(config.DB_PATH)
    try:
        conn.execute(
            "INSERT INTO events (event_id, timestamp, source, actor_id, event_type, "
            "payload_summary, flags, action, request_id, content, risk_score) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(uuid.uuid4()),
                datetime.now(timezone.utc).isoformat(),
                source,
                actor_id,
                event_type,
                payload_summary,
                json.dumps(flags),
                action,
                request_id,
                content,
                risk_score,
            ),
        )
        conn.commit()
    finally:
        conn.close()
