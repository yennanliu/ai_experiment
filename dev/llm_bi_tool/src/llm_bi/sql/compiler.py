"""Compile a ValidatedSpec into one SQLite SELECT (tech design §3.4, §12).

Deterministic and pure. Built with sqlglot's expression builder, so SQL is
never assembled from strings and every user value is a bound parameter.
The correctness rules live here:

- a metric's own filters go *inside* its aggregate (CASE WHEN), so metrics
  with different filters can share one query and filters never drop groups
- ratios are SUM-level: numerator * 1.0 / NULLIF(denominator, 0)
- joins follow the semantic model's many-to-one / one-to-one paths only
  (the validator has already refused fan-out), as LEFT JOINs, so rows with
  no match are kept; string dimensions show them as '(unknown)'
- derived tables become CTEs
- transforms are window functions over the grouped result (sql/transforms.py);
  for period-over-period the query also reads the bucket before the range
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from llm_bi.semantic.model import JoinStep, SemanticModel
from llm_bi.semantic.validator import ValidatedSpec
from llm_bi.sql.transforms import IN_RANGE, bucket_start, previous_bucket, transform_label, with_transforms

UNKNOWN = "(unknown)"

_BUCKETS = {
    "day": "DATE({c})",
    "week": "DATE({c}, 'weekday 0', '-6 days')",  # ISO week: Monday start
    "month": "STRFTIME('%Y-%m-01', {c})",
    "quarter": "PRINTF('%s-%02d-01', STRFTIME('%Y', {c}), ((CAST(STRFTIME('%m', {c}) AS INTEGER) - 1) / 3) * 3 + 1)",
    "year": "STRFTIME('%Y-01-01', {c})",
}


@dataclass(frozen=True)
class OutputColumn:
    name: str
    label: str
    role: str  # time | dimension | metric | transform
    type: str  # string | number | date
    format: str | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "label": self.label, "role": self.role, "type": self.type, "format": self.format}


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: dict
    columns: list[OutputColumn]


def label(name: str, model: SemanticModel | None = None) -> str:
    """Display label: the model's `label` if it gives one, else the name in words."""
    if model is not None:
        item = model.metrics.get(name) or model.dimensions.get(name)
        if item is not None and item.label:
            return item.label
    return name.replace("_", " ").capitalize()


def _parse(sql: str) -> exp.Expression:
    return sqlglot.parse_one(sql, read="sqlite")


def _with_filters(sql: str, filters: list[str]) -> exp.Expression:
    """Push a metric's filters inside every aggregate it uses."""
    tree = _parse(sql)
    if not filters:
        return tree
    condition = exp.and_(*(sqlglot.condition(f, dialect="sqlite") for f in filters))

    def case(value: exp.Expression) -> exp.Expression:
        return exp.Case(ifs=[exp.If(this=condition.copy(), true=value)])

    for agg in list(tree.find_all(exp.AggFunc)):
        arg = agg.this
        if isinstance(arg, exp.Distinct):
            arg.set("expressions", [case(e) for e in arg.expressions])
        elif isinstance(arg, exp.Star) or arg is None:
            agg.set("this", case(exp.Literal.number(1)))
        else:
            agg.set("this", case(arg))
    return tree


def metric_expression(model: SemanticModel, name: str) -> exp.Expression:
    metric = model.metrics[name]
    if metric.kind == "ratio":
        numerator = metric_expression(model, metric.numerator)
        denominator = metric_expression(model, metric.denominator)
        return exp.Div(
            this=exp.Mul(this=numerator, expression=exp.Literal.number("1.0")),
            expression=exp.Nullif(this=denominator, expression=exp.Literal.number(0)),
        )
    return _with_filters(metric.sql, metric.filters)


def _join_steps(model: SemanticModel, base: str, tables: set[str]) -> list[JoinStep]:
    paths = sorted(((model.join_path(base, t), t) for t in tables - {base}), key=lambda p: (len(p[0]), p[1]))
    steps: list[JoinStep] = []
    joined = {base}
    for path, _ in paths:
        for step in path:
            if step.to_table not in joined:
                steps.append(step)
                joined.add(step.to_table)
    return steps


class _Params:
    def __init__(self):
        self.values: dict = {}

    def bind(self, value, name: str | None = None) -> exp.Placeholder:
        name = name or f"p{sum(1 for k in self.values if k.startswith('p'))}"
        self.values[name] = value
        return exp.Placeholder(this=name)


def _filter_condition(expr: exp.Expression, op: str, values: list, params: _Params) -> exp.Expression:
    if op == "is_null":
        return exp.Is(this=expr, expression=exp.Null())
    if op == "is_not_null":
        return exp.Not(this=exp.Is(this=expr, expression=exp.Null()))
    if op in ("in", "not_in"):
        condition = exp.In(this=expr, expressions=[params.bind(v) for v in values])
        return exp.Not(this=condition) if op == "not_in" else condition
    if op == "between":
        return exp.Between(this=expr, low=params.bind(values[0]), high=params.bind(values[1]))
    node = {"=": exp.EQ, "!=": exp.NEQ, ">": exp.GT, ">=": exp.GTE, "<": exp.LT, "<=": exp.LTE}[op]
    return node(this=expr, expression=params.bind(values[0]))


def compile_query(v: ValidatedSpec, model: SemanticModel) -> CompiledQuery:
    params = _Params()
    base = v.base_table

    needed: set[str] = {base}
    for name in v.metrics:
        needed |= model.metrics[name].referenced_tables
    for name in v.dimensions:
        needed |= model.dimensions[name].referenced_tables
    for f in v.filters:
        needed |= model.dimensions[f.field].referenced_tables
    steps = _join_steps(model, base, needed)

    select: list[exp.Expression] = []
    columns: list[OutputColumn] = []
    if v.time and v.time.grain:
        column = f"{v.time.table}.{v.time.column}"
        select.append(exp.alias_(_parse(_BUCKETS[v.time.grain].format(c=column)), v.time.grain))
        columns.append(OutputColumn(v.time.grain, label(v.time.grain), "time", "date"))
    for name in v.dimensions:
        dim = model.dimensions[name]
        expr = _parse(dim.sql)
        dim_type = dim.type or "string"
        if dim_type == "string":
            expr = exp.Coalesce(this=expr, expressions=[exp.Literal.string(UNKNOWN)])
        select.append(exp.alias_(expr, name))
        columns.append(OutputColumn(name, label(name, model), "dimension", dim_type))
    for name in v.metrics:
        select.append(exp.alias_(metric_expression(model, name), name))
        columns.append(OutputColumn(name, label(name, model), "metric", "number", model.metrics[name].format))

    query = exp.select(*select).from_(exp.to_table(base))
    for step in steps:
        query = query.join(exp.to_table(step.to_table), on=sqlglot.condition(step.on, dialect="sqlite"), join_type="left")

    pop = any(t.type == "period_over_period" for t in v.transforms)
    look_back = pop and v.time is not None and v.time.start is not None
    conditions: list[exp.Expression] = []
    if v.time and v.time.start and v.time.end:
        column = exp.column(v.time.column, table=v.time.table)
        in_range = exp.GTE(this=column, expression=params.bind(v.time.start.isoformat(), "start"))
        if look_back:
            # The previous bucket, in full, so the first bucket shown has something to compare
            # with; the part of the first bucket before the range start stays out.
            first = bucket_start(v.time.grain, v.time.start)
            previous = exp.and_(
                exp.GTE(this=column.copy(), expression=params.bind(previous_bucket(v.time.grain, first).isoformat(), "previous_start")),
                exp.LT(this=column.copy(), expression=params.bind(first.isoformat(), "previous_end")),
            )
            conditions.append(exp.paren(exp.or_(in_range, previous)))
            query = query.select(exp.alias_(  # hidden: does the bucket hold rows inside the range?
                exp.Max(this=exp.Case(ifs=[exp.If(this=in_range.copy(), true=exp.Literal.number(1))],
                                      default=exp.Literal.number(0))),
                IN_RANGE,
            ), copy=False)
        else:
            conditions.append(in_range)
        conditions.append(exp.LT(this=column.copy(), expression=params.bind(v.time.end.isoformat(), "end")))
    for f in v.filters:
        conditions.append(_filter_condition(_parse(model.dimensions[f.field].sql), f.op, f.values, params))
    if conditions:
        query = query.where(exp.and_(*conditions))

    group_count = (1 if v.time and v.time.grain else 0) + len(v.dimensions)
    if group_count:
        query = query.group_by(*(exp.Literal.number(i) for i in range(1, group_count + 1)))
    derived = [t for t in [base, *(s.to_table for s in steps)] if model.tables[t].derived]
    ctes = [(name, _parse(model.tables[name].sql)) for name in derived]
    if v.transforms:
        query, ctes_ = with_transforms(query, [c.name for c in columns], v, look_back)
        ctes += ctes_  # after the derived tables they may read
        columns = columns + [
            OutputColumn(t.column, transform_label(t, v, label(t.metric, model)), "transform", "number", "percent")
            for t in v.transforms
        ]
    if v.sort:
        query = query.order_by(*(exp.Ordered(this=exp.column(s.field), desc=s.dir == "desc") for s in v.sort))
    query = query.limit(v.limit)
    for name, body in ctes:
        query = query.with_(name, as_=body)
    return CompiledQuery(sql=query.sql(dialect="sqlite"), params=params.values, columns=columns)
