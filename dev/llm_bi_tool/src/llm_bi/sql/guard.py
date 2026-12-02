"""SQL guard: two independent layers (tech design §12).

1. check_sql — parse with sqlglot and reject anything but one read-only
   SELECT with a LIMIT, over known tables, using allow-listed functions.
2. authorizer — a SQLite authorizer callback: the database engine itself
   refuses every operation except reading known tables and calling
   allow-listed functions, even if the parse check were fooled.

Both are tested to block the full deny-list on their own.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

import sqlglot
from sqlglot import exp

# Function names as sqlglot reports them (parse layer)...
PARSE_FUNCTIONS = {
    "SUM", "COUNT", "AVG", "MIN", "MAX", "TOTAL", "COALESCE", "NULLIF", "IFNULL", "CAST", "CASE", "IF",
    "DATE", "PRINTF", "TIME_TO_STR", "STRFTIME", "TS_OR_DS_TO_TIMESTAMP", "ROUND", "ABS",
    "LOWER", "UPPER", "LENGTH", "SUBSTRING", "SUBSTR", "TRIM", "LAG", "LEAD", "ROW_NUMBER",
    "RANK", "DENSE_RANK", "FIRST_VALUE", "LAST_VALUE", "AND", "OR",
}
# ...and as SQLite names them (authorizer layer).
SQLITE_FUNCTIONS = {
    "sum", "count", "avg", "min", "max", "total", "coalesce", "nullif", "ifnull", "date", "printf",
    "strftime", "round", "abs", "lower", "upper", "length", "substr", "substring", "trim", "lag", "lead",
    "row_number", "rank", "dense_rank", "first_value", "last_value",
}
_ADMIN = (exp.Pragma, exp.Attach, exp.Detach)
_ADMIN_KEYWORDS = {"PRAGMA", "ATTACH", "DETACH", "VACUUM", "REINDEX", "ANALYZE"}


class GuardError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _function_name(node: exp.Func) -> str:
    return node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name()


def check_sql(sql: str, allowed_tables: set[str]) -> None:
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise GuardError("guard_not_select", f"SQL could not be parsed: {str(exc).splitlines()[0]}") from None
    if len(statements) != 1:
        raise GuardError("guard_multiple_statements", f"Expected exactly one statement, found {len(statements)}.")
    tree = statements[0]

    if isinstance(tree, exp.Command):  # sqlglot's fallback for syntax it doesn't model
        keyword = str(tree.this).upper()
        code = "guard_forbidden" if keyword in _ADMIN_KEYWORDS else "guard_not_select"
        raise GuardError(code, f"{keyword} statements are not allowed.")
    if isinstance(tree, _ADMIN):
        raise GuardError("guard_forbidden", f"{type(tree).__name__.upper()} statements are not allowed.")
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise GuardError("guard_not_select", f"Only SELECT is allowed, got {type(tree).__name__.upper()}.")
    for node in tree.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, *_ADMIN)):
            raise GuardError("guard_not_select", f"{type(node).__name__.upper()} is not allowed inside a query.")
    if not tree.args.get("limit"):
        raise GuardError("guard_missing_limit", "Queries must have a LIMIT.")

    ctes = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables} | ctes
    for table in tree.find_all(exp.Table):
        if table.name.lower() not in allowed:
            raise GuardError("guard_unknown_table", f"Table {table.name!r} is not part of the semantic model.")
    for func in tree.find_all(exp.Func):
        name = _function_name(func)
        if name not in PARSE_FUNCTIONS:
            raise GuardError("guard_forbidden_function", f"Function {name} is not allowed.")


def authorizer(allowed_tables: set[str]) -> Callable:
    tables = {t.lower() for t in allowed_tables}

    def callback(action, arg1, arg2, _db, _source):
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and (arg1 or "").lower() in tables:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in SQLITE_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return callback
