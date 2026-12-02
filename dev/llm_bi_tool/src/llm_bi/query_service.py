"""Query service: spec → validate → compile → guard → execute → checks (tech design §2).

Every run, ok or not, adds one query log entry.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from datetime import datetime, timedelta

import sqlglot

from llm_bi.checks import check_result, reconcile
from llm_bi.semantic.validator import ResolvedTime, ValidatedSpec, ValidationFailed, validate
from llm_bi.sql.compiler import CompiledQuery, compile_query, label
from llm_bi.sql.executor import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, DataSource, ExecutionError, QueryTimeout, execute
from llm_bi.sql.guard import GuardError

GRAINS = ["day", "week", "month", "quarter", "year"]
_OP_TEXT = {"=": "is", "!=": "is not", ">": ">", ">=": "≥", "<": "<", "<=": "≤"}


class QueryFailed(Exception):
    def __init__(self, http_status: int, errors: list[dict]):
        super().__init__("; ".join(f"{e['code']}: {e['message']}" for e in errors))
        self.http_status = http_status
        self.errors = errors

    @property
    def status(self) -> str:
        return "rejected" if self.http_status < 500 else "error"

    def to_dict(self) -> dict:
        return {"status": self.status, "errors": self.errors}


def _error(stage: str, code: str, message: str, suggestions: list[str] | None = None) -> dict:
    return {"stage": stage, "code": code, "message": message, "suggestions": suggestions or [], "path": None}


class ListQueryLog:
    """In-memory query log; the app store (B5) provides a persistent one."""

    def __init__(self):
        self.entries: list[dict] = []

    def add(self, entry: dict) -> None:
        self.entries.append(entry)


# --- text ------------------------------------------------------------------


def _words(name: str) -> str:
    return name.replace("_", " ")


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _value(v) -> str:
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _filter_text(f) -> str:
    field = _words(f.field)
    if f.op == "is_null":
        return f"{field} is empty"
    if f.op == "is_not_null":
        return f"{field} is not empty"
    if f.op == "between":
        return f"{field} between {_value(f.values[0])} and {_value(f.values[1])}"
    if f.op in ("in", "not_in"):
        return f"{field} {'in' if f.op == 'in' else 'not in'} ({', '.join(_value(v) for v in f.values)})"
    return f"{field} {_OP_TEXT[f.op]} {_value(f.values[0])}"


def range_text(t: ResolvedTime | None) -> str | None:
    """Inclusive, human-readable range; the stored end is exclusive."""
    if not t or not t.start or not t.end:
        return None
    return f"{t.start.isoformat()} to {(t.end - timedelta(days=1)).isoformat()}"


def interpretation(v: ValidatedSpec, explicit_limit: bool, model=None) -> str:
    head = _join([label(v.metrics[0], model), *(_words(m) for m in v.metrics[1:])])
    groups = ([v.time.grain] if v.time and v.time.grain else []) + [_words(d) for d in v.dimensions]
    if groups:
        head += " by " + _join(groups)
    parts = [head, *(_filter_text(f) for f in v.filters), range_text(v.time) or "all time"]
    if explicit_limit and v.sort:
        first = v.sort[0]
        parts.append(f"{'top' if first.dir == 'desc' else 'bottom'} {v.limit} by {_words(first.field)}")
    return ", ".join(parts)


def effective_spec(chart: dict) -> dict:
    """The spec a chart runs: a KPI tile with compare = period_over_period also asks for the
    change of each metric vs the previous period (needs a time grain; the stored chart is untouched)."""
    spec = chart["query_spec"]
    viz = chart.get("viz_spec") or {}
    if viz.get("type") != "kpi" or viz.get("compare") != "period_over_period":
        return spec
    if not (spec.get("time") or {}).get("grain"):
        return spec
    have = {(t.get("type"), t.get("metric")) for t in spec.get("transforms") or []}
    extra = [{"type": "period_over_period", "metric": m} for m in spec.get("metrics", [])
             if ("period_over_period", m) not in have]
    return {**spec, "transforms": [*(spec.get("transforms") or []), *extra]} if extra else spec


def metric_definition(model, name: str) -> dict:
    m = model.metrics[name]
    if m.kind == "ratio":
        sql = f"{m.numerator} / {m.denominator}"
    else:
        sql = m.sql + (" WHERE " + " AND ".join(m.filters) if m.filters else "")
    return {"name": name, "description": m.description, "sql": sql}


# --- service ---------------------------------------------------------------


class QueryService:
    def __init__(
        self,
        source: DataSource,
        now: Callable[[], datetime],
        log: ListQueryLog | None = None,
        max_rows: int = DEFAULT_MAX_ROWS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ):
        self.source = source
        self.now = now
        self.log = log if log is not None else ListQueryLog()
        self.max_rows = max_rows
        self.timeout_s = timeout_s

    def run(self, spec: dict, user_text: str | None = None, intent: str | None = None) -> dict:
        started = time.monotonic()
        entry = {"status": "ok", "row_count": None, "sql_text": None, "query_spec": spec,
                 "duration_ms": 0, "error_code": None, "error_stage": None, "user_text": user_text, "intent": intent}
        try:
            result = self._run(spec, entry)
            entry["row_count"] = result["row_count"]
        except QueryFailed as failure:
            first = failure.errors[0]
            entry.update(status=failure.status, error_code=first["code"], error_stage=first["stage"],
                         error=first["message"])
            raise
        finally:
            # Written last and complete: a persistent log stores a copy, not a reference.
            entry["duration_ms"] = int((time.monotonic() - started) * 1000)
            self.log.add(entry)
        result["duration_ms"] = entry["duration_ms"]
        return result

    def run_chart(self, chart: dict, user_text: str | None = None, intent: str | None = None) -> dict:
        """Run a saved chart's effective spec. Errors about the comparison a KPI adds by itself
        are left out: the user never wrote it, and the chart's own errors say what's wrong."""
        spec = effective_spec(chart)
        try:
            return self.run(spec, user_text=user_text, intent=intent)
        except QueryFailed as failure:
            own = len(chart["query_spec"].get("transforms") or [])
            added = {f"transforms[{i}]" for i in range(own, len(spec.get("transforms") or []))}
            kept = [e for e in failure.errors if (e.get("path") or "").split(".")[0] not in added]
            if kept and len(kept) < len(failure.errors):
                raise QueryFailed(failure.http_status, kept) from None
            raise

    def _run(self, spec: dict, entry: dict) -> dict:
        self.source.refresh_if_changed()
        model = self.source.model
        now = self.now()
        try:
            v = validate(spec, model, now)
        except ValidationFailed as exc:
            raise QueryFailed(400, [e.to_dict() for e in exc.errors]) from None
        entry["query_spec"] = v.to_spec_dict()

        compiled = self._compile(v, model)
        entry["sql_text"] = compiled.sql
        result = self._execute(compiled, v)
        rows = result.rows
        total = None
        if result.truncated or len(rows) == v.limit:  # the LIMIT or the row cap may have cut rows off
            total = self._count(compiled)
        truncated = total is not None and total > len(rows)

        warnings = check_result(compiled.columns, rows, truncated=truncated, range_text=range_text(v.time),
                                total_rows_hint=total)
        explicit_limit = isinstance(spec, dict) and spec.get("limit") is not None
        if rows and not truncated and not explicit_limit:
            warnings += self._reconcile(v, model, compiled, rows)

        return {
            "columns": [c.to_dict() for c in compiled.columns],
            "rows": rows,
            "spec": v.to_spec_dict(),
            "interpretation": interpretation(v, explicit_limit, model),
            "sql": compiled.sql,
            "params": compiled.params,
            "resolved_time": None if v.time is None else {
                "start": v.time.start.isoformat() if v.time.start else None,
                "end": v.time.end.isoformat() if v.time.end else None,
                "grain": v.time.grain,
            },
            "metrics_used": [metric_definition(model, m) for m in v.metrics],
            "warnings": [w.to_dict() for w in warnings],
            "row_count": len(rows),
            "truncated": truncated,
            "as_of": now.isoformat(),
            "duration_ms": 0,
        }

    def _compile(self, v: ValidatedSpec, model) -> CompiledQuery:
        try:
            return compile_query(v, model)
        except Exception as exc:  # any compiler failure is our bug, not the user's
            raise QueryFailed(500, [_error("compile", "compile_error", f"Could not build SQL: {exc}")]) from None

    def _execute(self, compiled: CompiledQuery, v: ValidatedSpec | None):
        try:
            return execute(self.source.conn, compiled.sql, compiled.params, self.source.allowed_tables,
                           timeout_s=self.timeout_s, max_rows=self.max_rows)
        except GuardError as exc:
            raise QueryFailed(500, [_error("guard", exc.code, exc.message)]) from None
        except QueryTimeout as exc:
            grain = v.time.grain if v and v.time else None
            coarser = GRAINS[GRAINS.index(grain) + 1:][:2] if grain else []
            hint = " Try a coarser grain or a shorter range." if coarser else " Try a shorter range or fewer dimensions."
            raise QueryFailed(504, [_error("execute", exc.code, str(exc) + hint, coarser)]) from None
        except ExecutionError as exc:
            raise QueryFailed(500, [_error("execute", exc.code, f"The query failed: {exc}")]) from None

    def _count(self, compiled: CompiledQuery) -> int:
        """Rows the query would return without its LIMIT (runs through the same guard)."""
        tree = sqlglot.parse_one(compiled.sql, read="sqlite")
        tree.set("limit", None)
        sql = f"SELECT COUNT(*) AS n FROM ({tree.sql(dialect='sqlite')}) LIMIT 1"
        return self._execute(CompiledQuery(sql, compiled.params, []), None).rows[0][0]

    def _reconcile(self, v: ValidatedSpec, model, compiled: CompiledQuery, rows) -> list:
        """Additive metrics grouped by something must add up to the ungrouped total."""
        grouped = bool(v.dimensions) or bool(v.time and v.time.grain)
        additive = [m for m in v.metrics if model.metrics[m].kind == "simple" and model.metrics[m].additive]
        if not grouped or not additive:
            return []
        time_ = dataclasses.replace(v.time, grain=None) if v.time else None
        total_spec = dataclasses.replace(v, metrics=additive, dimensions=[], time=time_, sort=[], transforms=[], limit=1)
        total = self._execute(compile_query(total_spec, model), None)
        totals = dict(zip(additive, total.rows[0])) if total.rows else {}
        return reconcile(compiled.columns, rows, totals)
