"""Persistent query log in app.db: one row per query (tech design §6)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime

_COLUMNS = ("user_text", "intent", "sql_text", "duration_ms", "row_count", "status", "error_stage", "error_code", "error")


class QueryLog:
    def __init__(self, conn: sqlite3.Connection, now: Callable[[], datetime]):
        self.conn = conn
        self.now = now

    def add(self, entry: dict) -> None:
        spec = entry.get("query_spec")
        values = [self.now().isoformat(timespec="seconds"), None if spec is None else json.dumps(spec, ensure_ascii=False)]
        values += [entry.get(c) for c in _COLUMNS]
        self.conn.execute(
            f"INSERT INTO query_log (ts, query_spec, {', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(values))})",
            values,
        )

    def recent(self, n: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (n,)).fetchall()
        return [dict(r) for r in rows]
