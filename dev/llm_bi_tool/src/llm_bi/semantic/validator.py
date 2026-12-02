"""Query spec validation (tech design §3.6).

validate(spec, model, now) is a pure function: no database, no LLM. It
checks the shape (Pydantic), then the meaning against the semantic model,
collects *all* errors, and returns a normalized ValidatedSpec that the
compiler and the interpretation echo use.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from datetime import date, datetime

from pydantic import ValidationError

from llm_bi.semantic.dates import KEYWORDS_HELP, UNITS, UnknownRange, bucket_count, resolve_range
from llm_bi.semantic.model import JoinPathError, SemanticModel
from llm_bi.semantic.spec import QuerySpec

MAX_DIMENSIONS = 2
MAX_POINTS = 1000
DEFAULT_LIMIT = 1000
RANGE_OPS = {">", ">=", "<", "<=", "between"}
VALUE_OPS = {"=", "!=", "in", "not_in"}
TRANSFORM_SUFFIX = {"period_over_period": "pop_change", "pct_of_total": "pct_of_total"}


# --- result types --------------------------------------------------------


@dataclass(frozen=True)
class SpecError:
    code: str
    message: str
    path: str | None = None
    suggestions: list[str] = field(default_factory=list)
    stage: str = "validate"

    def to_dict(self) -> dict:
        return {"stage": self.stage, "code": self.code, "message": self.message,
                "suggestions": list(self.suggestions), "path": self.path}


class ValidationFailed(Exception):
    def __init__(self, errors: list[SpecError]):
        self.errors = errors
        super().__init__("; ".join(f"{e.code}: {e.message}" for e in errors))


@dataclass(frozen=True)
class ResolvedTime:
    grain: str | None
    start: date | None
    end: date | None
    table: str
    column: str


@dataclass(frozen=True)
class Filter:
    field: str
    op: str
    values: list


@dataclass(frozen=True)
class Sort:
    field: str
    dir: str


@dataclass(frozen=True)
class Transform:
    type: str
    metric: str

    @property
    def column(self) -> str:
        return f"{self.metric}_{TRANSFORM_SUFFIX[self.type]}"


@dataclass(frozen=True)
class ValidatedSpec:
    metrics: list[str]
    dimensions: list[str]
    time: ResolvedTime | None
    filters: list[Filter]
    sort: list[Sort]
    limit: int
    transforms: list[Transform]
    base_table: str

    def to_spec_dict(self) -> dict:
        """The normalized spec in contract form (query_result.spec)."""
        time = None
        if self.time:
            time = {"grain": self.time.grain}
            if self.time.start or self.time.end:
                time["range"] = {"start": self.time.start.isoformat(), "end": self.time.end.isoformat()}
        out = {
            "metrics": list(self.metrics),
            "dimensions": list(self.dimensions),
            "time": time,
            "filters": [{"field": f.field, "op": f.op, "values": list(f.values)} for f in self.filters],
            "sort": [{"field": s.field, "dir": s.dir} for s in self.sort],
            "limit": self.limit,
            "transforms": [{"type": t.type, "metric": t.metric} for t in self.transforms],
        }
        if out["time"] is None:
            del out["time"]
        return out


# --- helpers -------------------------------------------------------------


def closest(name: str, candidates: dict[str, str], n: int = 3) -> list[str]:
    """Closest canonical names; candidates maps every name and alias -> canonical."""
    matches = difflib.get_close_matches(name, list(candidates), n=n * 2, cutoff=0.6)
    return list(dict.fromkeys(candidates[m] for m in matches))[:n]


def _names(items: dict) -> dict[str, str]:
    out = {name: name for name in items}
    for item in items.values():
        for alias in item.aliases:
            out.setdefault(alias, item.name)
    return out


def _shape_path(loc: tuple) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif part in ("str", "int", "float", "DateRange", "function-after[...]"):
            continue
        else:
            out += f".{part}" if out else str(part)
    return out


def _coerce_number(value):
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, (int, float)):
        return value
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise ValueError
    return int(number) if number.is_integer() and "." not in str(value) else number


# --- validate ------------------------------------------------------------


def validate(spec: dict, model: SemanticModel, now: datetime) -> ValidatedSpec:
    try:
        parsed = QuerySpec.model_validate(spec)
    except ValidationError as exc:
        raise ValidationFailed(
            [
                SpecError("invalid_shape", err["msg"], _shape_path(err["loc"]) or None)
                for err in exc.errors()
            ]
        ) from None

    errors: list[SpecError] = []
    metric_names = _names(model.metrics)
    dimension_names = _names(model.dimensions)

    # metrics
    metrics: list[str] = []
    for i, name in enumerate(parsed.metrics):
        metric = model.resolve_metric(name)
        if metric is None:
            suggestions = closest(name, metric_names)
            hint = f" Did you mean {suggestions[0]!r}?" if suggestions else ""
            errors.append(SpecError("unknown_metric", f"There is no metric called {name!r}.{hint}", f"metrics[{i}]", suggestions))
        elif not model.is_available("metric", metric.name):
            errors.append(SpecError("metric_unavailable", f"Metric {metric.name!r} is unavailable: {model.unavailable_reason('metric', metric.name)}", f"metrics[{i}]"))
        elif metric.name not in metrics:
            metrics.append(metric.name)

    base_tables = sorted({model.metrics[m].table for m in metrics})
    base = base_tables[0] if len(base_tables) == 1 else None
    if len(base_tables) > 1:
        errors.append(SpecError("incompatible_metrics", f"These metrics come from different tables ({', '.join(base_tables)}) and can't be shown together yet.", "metrics"))

    def check_reachable(tables, path):
        if base is None:
            return
        for table in sorted(set(tables) - {base}):
            try:
                model.join_path(base, table)
            except JoinPathError as exc:
                errors.append(SpecError(exc.code, exc.message[0].upper() + exc.message[1:] + ".", path))
                return

    for i, name in enumerate(metrics):
        check_reachable(model.metrics[name].referenced_tables, f"metrics[{i}]")

    # dimensions
    dimensions: list[str] = []
    for i, name in enumerate(parsed.dimensions):
        dim = model.resolve_dimension(name)
        if dim is None:
            suggestions = closest(name, dimension_names)
            hint = f" Did you mean {suggestions[0]!r}?" if suggestions else ""
            errors.append(SpecError("unknown_dimension", f"There is no dimension called {name!r}.{hint}", f"dimensions[{i}]", suggestions))
            continue
        if not model.is_available("dimension", dim.name):
            errors.append(SpecError("metric_unavailable", f"Dimension {dim.name!r} is unavailable: {model.unavailable_reason('dimension', dim.name)}", f"dimensions[{i}]"))
            continue
        check_reachable(dim.referenced_tables, f"dimensions[{i}]")
        if dim.name not in dimensions:
            dimensions.append(dim.name)
    if len(dimensions) > MAX_DIMENSIONS:
        errors.append(SpecError("too_many_dimensions", f"At most {MAX_DIMENSIONS} dimensions (plus time) are supported; got {len(dimensions)}.", "dimensions"))

    # filters
    filters: list[Filter] = []
    for i, f in enumerate(parsed.filters):
        path = f"filters[{i}]"
        dim = model.resolve_dimension(f.field)
        if dim is None:
            if model.resolve_metric(f.field):
                msg = f"{f.field!r} is a metric; filters can only use dimensions."
                suggestions = []
            else:
                suggestions = closest(f.field, dimension_names)
                msg = f"There is no dimension called {f.field!r} to filter on."
            errors.append(SpecError("unknown_filter_field", msg, f"{path}.field", suggestions))
            continue
        if not model.is_available("dimension", dim.name):
            errors.append(SpecError("metric_unavailable", f"Dimension {dim.name!r} is unavailable: {model.unavailable_reason('dimension', dim.name)}", f"{path}.field"))
            continue
        check_reachable(dim.referenced_tables, f"{path}.field")

        expected = {"between": (2, 2), "in": (1, None), "not_in": (1, None), "is_null": (0, 0), "is_not_null": (0, 0)}.get(f.op, (1, 1))
        low, high = expected
        if len(f.values) < low or (high is not None and len(f.values) > high):
            want = f"{low}" if low == high else f"at least {low}"
            errors.append(SpecError("bad_filter_values", f"Operator {f.op!r} needs {want} value(s); got {len(f.values)}.", f"{path}.values"))
            continue

        dim_type = dim.type or "string"
        if f.op in RANGE_OPS and dim_type not in ("number", "date"):
            errors.append(SpecError("op_not_allowed_for_type", f"Operator {f.op!r} needs a number or date; {dim.name} is {dim_type}.", f"{path}.op"))
            continue

        values = []
        bad = False
        for value in f.values:
            try:
                if dim_type == "number":
                    values.append(_coerce_number(value))
                elif dim_type == "date":
                    values.append(date.fromisoformat(str(value)).isoformat())
                else:
                    values.append(str(value))
            except ValueError:
                errors.append(SpecError("bad_value_type", f"{value!r} is not a valid {dim_type} for {dim.name}.", f"{path}.values"))
                bad = True
                break
        if bad:
            continue

        if dim.values is not None and f.op in VALUE_OPS:
            fixed = []
            for value in values:
                if value in dim.values:
                    fixed.append(value)
                    continue
                same_case = [v for v in dim.values if v.lower() == str(value).lower()]
                if len(same_case) == 1:
                    fixed.append(same_case[0])
                    continue
                suggestions = same_case or difflib.get_close_matches(str(value), dim.values, n=3, cutoff=0.5)
                errors.append(SpecError("unknown_value", f"{dim.name} has no value {value!r}.", f"{path}.values", suggestions))
                bad = True
            if bad:
                continue
            values = fixed
        filters.append(Filter(dim.name, f.op, values))

    # time
    time: ResolvedTime | None = None
    if parsed.time is not None:
        grain = parsed.time.grain
        start = end = None
        ok = True
        rng = parsed.time.range
        if isinstance(rng, str):
            try:
                start, end = resolve_range(rng, now)
            except UnknownRange:
                errors.append(SpecError("unknown_time_range", f"Unknown time range {rng!r}. Use one of: {KEYWORDS_HELP}.", "time.range"))
                ok = False
        elif rng is not None:
            start, end = rng.start, rng.end
            if start >= end:
                errors.append(SpecError("invalid_time_range", f"The time range {start} to {end} is empty or reversed.", "time.range"))
                ok = False
        table = model.tables.get(base) if base else None
        if ok and not grain and start is None and end is None:
            table = None  # "all time" with no grain is no time at all: fine on tables without a time column
        if table is not None:
            if not table.time_column:
                errors.append(SpecError("no_time_column", f"{base} has no time column, so a time grain or range can't be used here.", "time"))
                ok = False
            elif not model.is_available("time_column", base):
                errors.append(SpecError("no_time_column", model.unavailable_reason("time_column", base), "time"))
                ok = False
        if ok and grain and start and end:
            multiplier = 1
            for name in dimensions:
                values = model.dimensions[name].values
                multiplier *= len(values) if values else 1
            points = bucket_count(grain, start, end) * multiplier
            if points > MAX_POINTS:
                coarser = [g for g in UNITS[UNITS.index(grain) + 1:] if bucket_count(g, start, end) * multiplier <= MAX_POINTS]
                errors.append(SpecError("too_many_points", f"This would produce about {points:,} points (limit {MAX_POINTS:,}). Try a coarser grain or a shorter range.", "time.grain", coarser))
                ok = False
        if ok and table is not None:
            time = ResolvedTime(grain, start, end, base, table.time_column)

    # transforms
    transforms: list[Transform] = []
    for i, t in enumerate(parsed.transforms):
        metric = model.resolve_metric(t.metric)
        if metric is None or metric.name not in metrics:
            errors.append(SpecError("transform_invalid", f"The transform uses {t.metric!r}, which isn't one of the selected metrics.", f"transforms[{i}].metric", list(metrics)))
            continue
        if t.type == "period_over_period" and not (parsed.time and parsed.time.grain):
            errors.append(SpecError("transform_needs_time", "Period-over-period change needs a time grain (e.g. month).", f"transforms[{i}]"))
            continue
        transforms.append(Transform(t.type, metric.name))

    # sort
    grain = parsed.time.grain if parsed.time else None
    sortable = {**{n: n for n in metrics}, **{n: n for n in dimensions}}
    for alias, canonical in {**metric_names, **dimension_names}.items():
        if canonical in sortable:
            sortable[alias] = canonical
    if grain:
        sortable[grain] = grain
    for t in transforms:
        sortable[t.column] = t.column
    sort: list[Sort] = []
    for i, s in enumerate(parsed.sort):
        if s.field not in sortable:
            errors.append(SpecError("sort_field_not_selected", f"Can't sort by {s.field!r}: it isn't selected.", f"sort[{i}].field", sorted(set(sortable.values()))))
        else:
            sort.append(Sort(sortable[s.field], s.dir))
    if not parsed.sort:
        if grain:
            sort = [Sort(grain, "asc")]
        elif dimensions and metrics:
            sort = [Sort(metrics[0], "desc")]

    if errors:
        raise ValidationFailed(errors)
    return ValidatedSpec(
        metrics=metrics, dimensions=dimensions, time=time, filters=filters, sort=sort,
        limit=parsed.limit or DEFAULT_LIMIT, transforms=transforms, base_table=base,
    )
