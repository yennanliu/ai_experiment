"""Run guarded SQL on the read-only data source (tech design §2, §6, §12)."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from llm_bi.semantic import SemanticModel, check_schema
from llm_bi.sql.guard import GuardError, authorizer, check_sql

DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_ROWS = 10_000
_PROGRESS_EVERY = 1_000  # SQLite VM instructions between timeout checks


class QueryTimeout(Exception):
    code = "query_timeout"

    def __init__(self, timeout_s: float):
        super().__init__(f"The query took longer than {timeout_s:g} s.")
        self.timeout_s = timeout_s


class ExecutionError(Exception):
    code = "execution_error"


@dataclass(frozen=True)
class ExecResult:
    columns: list[str]
    rows: list[list]
    truncated: bool
    duration_ms: int


def open_readonly(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    return conn


def execute(
    conn: sqlite3.Connection,
    sql: str,
    params: dict,
    allowed_tables: set[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecResult:
    check_sql(sql, allowed_tables)
    deadline = time.monotonic() + timeout_s
    conn.set_authorizer(authorizer(allowed_tables))
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_EVERY)
    started = time.monotonic()
    try:
        try:
            conn.execute(f"EXPLAIN {sql}", params).fetchall()
        except sqlite3.Error as exc:
            raise GuardError("guard_explain_failed", f"SQL failed to prepare: {exc}") from None
        try:
            cursor = conn.execute(sql, params)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc):
                raise QueryTimeout(timeout_s) from None
            raise ExecutionError(str(exc)) from None
        except sqlite3.Error as exc:
            raise ExecutionError(str(exc)) from None
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None, 0)
    truncated = len(rows) > max_rows
    return ExecResult(
        columns=[d[0] for d in cursor.description],
        rows=[list(r) for r in rows[:max_rows]],
        truncated=truncated,
        duration_ms=int((time.monotonic() - started) * 1000),
    )


class DataSource:
    """The read-only data DB plus the semantic model checked against it.

    Re-checks the model whenever the DB file changes (FR-3.2).
    """

    def __init__(self, path: str | Path, model: SemanticModel, strict: bool = False):
        self.path = Path(path)
        self.base_model = model
        self.strict = strict
        self.conn = open_readonly(self.path)
        self._mtime = None
        self.model = model
        self.refresh_if_changed()

    @property
    def allowed_tables(self) -> set[str]:
        return {t.name for t in self.model.tables.values() if not t.derived}

    def refresh_if_changed(self) -> bool:
        mtime = self.path.stat().st_mtime_ns
        if mtime == self._mtime:
            return False
        if self._mtime is not None:  # file replaced or altered: reopen to see the new schema
            self.conn.close()
            self.conn = open_readonly(self.path)
        self.model = check_schema(self.base_model, self.conn, strict=self.strict)
        self._mtime = mtime
        return True
