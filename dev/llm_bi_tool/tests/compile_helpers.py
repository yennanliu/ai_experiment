"""Shared helpers for compiler tests: validate → compile → run."""

import datetime as dt
import sqlite3

from llm_bi.semantic.validator import validate
from llm_bi.sql.compiler import compile_query

NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))


def compiled(model, spec, now=NOW):
    return compile_query(validate(spec, model, now=now), model)


def run(conn: sqlite3.Connection, query) -> list[list]:
    return [list(row) for row in conn.execute(query.sql, query.params)]


def same_rows(actual, expected, ordered=False, tol=0.01):
    """Compare result rows; numbers within tol, NULLs exact, order optional."""

    def norm(row):
        return tuple(round(v / tol) * tol if isinstance(v, float) else v for v in row)

    def eq(a, b):
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                if abs(x - y) > tol:
                    return False
            elif x != y:
                return False
        return True

    if ordered:
        return len(actual) == len(expected) and all(eq(a, e) for a, e in zip(actual, expected))
    remaining = list(expected)
    for row in actual:
        match = next((e for e in remaining if eq(row, e)), None)
        if match is None:
            return False
        remaining.remove(match)
    return not remaining
