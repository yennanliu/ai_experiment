"""Check a semantic model against the live data source (FR-3.2, tech design §3.6, §8).

Returns a copy of the model in which every table, time column, join, metric
and dimension that can't work against this database is marked unavailable
with a human-readable reason. Everything else keeps working. Also fills in
dimension types (from column types) and sample values.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import sqlglot
from sqlglot import exp

from llm_bi.semantic.model import JoinPathError, SemanticModel

MAX_SAMPLE_VALUES = 200


class SchemaMismatchError(Exception):
    def __init__(self, reasons: dict[str, str]):
        self.reasons = reasons
        lines = "\n".join(f"  {key}: {reason}" for key, reason in sorted(reasons.items()))
        super().__init__(f"semantic model does not match the data source:\n{lines}")


def introspect(conn: sqlite3.Connection) -> dict[str, dict[str, str]]:
    """table -> {column (lower case) -> declared type}, for tables and views."""
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'")]
    out = {}
    for table in tables:
        out[table.lower()] = {row[1].lower(): (row[2] or "").upper() for row in conn.execute(f'PRAGMA table_info("{table}")')}
    return out


def _type_of(declared: str) -> str:
    if any(t in declared for t in ("INT", "REAL", "NUM", "FLOA", "DOUB", "DEC")):
        return "number"
    if "DATE" in declared or "TIME" in declared:
        return "date"
    return "string"


def check_schema(
    model: SemanticModel,
    conn: sqlite3.Connection,
    strict: bool = False,
    max_sample_values: int = MAX_SAMPLE_VALUES,
) -> SemanticModel:
    physical = introspect(conn)
    unavailable: dict[str, str] = {}
    columns: dict[str, list[str]] = {}
    types: dict[str, dict[str, str]] = {}

    # 1. tables
    for table in model.tables.values():
        key = f"table:{table.name}"
        if table.derived:
            try:
                cursor = conn.execute(f"SELECT * FROM ({table.sql}) AS _derived LIMIT 0")
            except sqlite3.Error as exc:
                unavailable[key] = f"derived table {table.name} SQL failed: {exc}"
                continue
            actual = [d[0] for d in cursor.description]
            missing = [c for c in table.columns or [] if c.lower() not in {a.lower() for a in actual}]
            if missing:
                unavailable[key] = f"derived table {table.name} does not return declared column(s): {', '.join(missing)}"
                continue
            columns[table.name] = list(table.columns or actual)
            types[table.name] = {c.lower(): "" for c in columns[table.name]}
        elif table.name.lower() not in physical:
            unavailable[key] = f"table {table.name} not found in data source"
        else:
            cols = physical[table.name.lower()]
            types[table.name] = cols
            columns[table.name] = list(cols)

    def missing_columns(refs) -> list[str]:
        problems = []
        for table, column in sorted(refs):
            if f"table:{table}" in unavailable:
                problems.append(unavailable[f"table:{table}"])
            elif column.lower() not in types.get(table, {}):
                problems.append(f"column {table}.{column} not found in data source")
        return problems

    # 2. time columns
    for table in model.tables.values():
        if table.time_column and f"table:{table.name}" not in unavailable:
            if table.time_column.lower() not in types.get(table.name, {}):
                unavailable[f"time_column:{table.name}"] = f"time column {table.name}.{table.time_column} not found in data source"

    # 3. joins
    for table in model.tables.values():
        for join in table.joins.values():
            problems = missing_columns(join.columns)
            for side in (join.from_table, join.to_table):
                if f"table:{side}" in unavailable:
                    problems.append(unavailable[f"table:{side}"])
            if problems:
                unavailable[f"join:{join.from_table}->{join.to_table}"] = "; ".join(dict.fromkeys(problems))

    checked = replace(model, unavailable=dict(unavailable), columns=columns)

    def reachability(base: str, refs) -> list[str]:
        problems = []
        for table in sorted({t for t, _ in refs} - {base}):
            try:
                checked.join_path(base, table)
            except JoinPathError as exc:
                problems.append(exc.message)
        return problems

    # 4. dimensions
    dimensions = {}
    for dim in model.dimensions.values():
        problems = missing_columns(dim.columns_used)
        if f"table:{dim.table}" in unavailable:
            problems.append(unavailable[f"table:{dim.table}"])
        problems += reachability(dim.table, dim.columns_used)
        if problems:
            unavailable[f"dimension:{dim.name}"] = "; ".join(dict.fromkeys(problems))
        dim_type = dim.type or _infer_type(dim, types)
        values = None
        if dim.sample_values and not problems:
            values = _sample_values(conn, model, dim, max_sample_values)
        dimensions[dim.name] = replace(dim, type=dim_type, values=values)

    # 5. metrics (simple first, ratios depend on them)
    for metric in model.metrics.values():
        if metric.kind != "simple":
            continue
        problems = missing_columns(metric.columns_used)
        if f"table:{metric.table}" in unavailable:
            problems.append(unavailable[f"table:{metric.table}"])
        problems += reachability(metric.table, metric.columns_used)
        if problems:
            unavailable[f"metric:{metric.name}"] = "; ".join(dict.fromkeys(problems))
    for metric in model.metrics.values():
        if metric.kind != "ratio":
            continue
        problems = [
            f"depends on unavailable metric {part}: {unavailable[f'metric:{part}']}"
            for part in (metric.numerator, metric.denominator)
            if f"metric:{part}" in unavailable
        ]
        if problems:
            unavailable[f"metric:{metric.name}"] = "; ".join(problems)

    if strict and unavailable:
        raise SchemaMismatchError(unavailable)
    return replace(model, unavailable=unavailable, columns=columns, dimensions=dimensions)


def _infer_type(dim, types: dict[str, dict[str, str]]) -> str:
    try:
        tree = sqlglot.parse_one(dim.sql, read="sqlite")
    except sqlglot.errors.ParseError:  # pragma: no cover - loader already rejected it
        return "string"
    if isinstance(tree, exp.Column) and tree.table:
        return _type_of(types.get(tree.table, {}).get(tree.name.lower(), ""))
    return "string"


def _sample_values(conn: sqlite3.Connection, model: SemanticModel, dim, limit: int) -> list[str] | None:
    if {t for t, _ in dim.columns_used} - {dim.table}:
        return None  # only single-table dimensions are sampled
    table = model.tables[dim.table]
    source = f"({table.sql}) AS {table.name}" if table.derived else f'"{table.name}" AS {table.name}'
    sql = f"SELECT DISTINCT {dim.sql} AS v FROM {source} WHERE v IS NOT NULL LIMIT {limit + 1}"
    rows = [str(r[0]) for r in conn.execute(sql)]
    if len(rows) > limit:
        return None
    return sorted(rows)
