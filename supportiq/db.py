"""Tiny SQLite layer: ticket storage, prediction logging and SQL analytics."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

import pandas as pd

from supportiq import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id INTEGER PRIMARY KEY,
    text      TEXT NOT NULL,
    category  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    endpoint   TEXT NOT NULL,
    model      TEXT NOT NULL,
    input_text TEXT NOT NULL,
    output     TEXT NOT NULL,
    confidence REAL,
    latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
"""


@contextmanager
def get_conn():
    config.ensure_dirs()
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as c:
        c.executescript(SCHEMA)


def insert_tickets(df: pd.DataFrame) -> None:
    with get_conn() as c:
        c.execute("DELETE FROM tickets")
        c.executemany(
            "INSERT INTO tickets (ticket_id, text, category) VALUES (?, ?, ?)",
            df[["ticket_id", "text", "category"]].itertuples(index=False, name=None),
        )


def load_tickets() -> pd.DataFrame:
    with get_conn() as c:
        return pd.read_sql_query("SELECT ticket_id, text, category FROM tickets", c)


def log_prediction(endpoint: str, model: str, input_text: str, output: str,
                   confidence: float | None, latency_ms: float) -> None:
    with get_conn() as c:
        c.execute(
            "INSERT INTO predictions (created_at, endpoint, model, input_text, output, confidence, latency_ms)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), endpoint, model, input_text, output,
             confidence, latency_ms),
        )


def recent_predictions(limit: int = 20) -> list[dict]:
    with get_conn() as c:
        rows = c.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def prediction_stats() -> list[dict]:
    """Aggregate usage analytics straight in SQL."""
    sql = """
    SELECT endpoint, model,
           COUNT(*)                       AS calls,
           ROUND(AVG(confidence), 3)      AS avg_confidence,
           ROUND(AVG(latency_ms), 2)      AS avg_latency_ms
    FROM predictions
    GROUP BY endpoint, model
    ORDER BY calls DESC
    """
    with get_conn() as c:
        return [dict(r) for r in c.execute(sql).fetchall()]
