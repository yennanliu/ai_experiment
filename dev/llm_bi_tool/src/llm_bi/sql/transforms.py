"""Transforms over a grouped result (FR-2.4, tech design §3.5).

- period_over_period: metric / previous bucket's metric - 1, per dimension
  combination; only the bucket exactly one grain earlier counts (a gap or
  the first period gives NULL, never a comparison with the wrong period),
  and a zero previous value gives NULL, not an error
- pct_of_total: metric / sum of the metric over all rows of the same time
  bucket (over all rows without a grain)

Both are window functions over the grouped query, which becomes a CTE.
"""

from __future__ import annotations

from datetime import date, timedelta

from sqlglot import exp

from llm_bi.semantic.validator import Transform, ValidatedSpec

# How far back the previous bucket is, as a SQLite date modifier.
_PREVIOUS = {"day": "-1 day", "week": "-7 days", "month": "-1 month", "quarter": "-3 months", "year": "-1 year"}
_BASE, _CALC, IN_RANGE = "_base", "_calc", "_in_range"


def bucket_start(grain: str, day: date) -> date:
    """First day of the bucket `day` falls in (matches _BUCKETS)."""
    if grain == "day":
        return day
    if grain == "week":
        return day - timedelta(days=day.weekday())
    if grain == "month":
        return day.replace(day=1)
    if grain == "quarter":
        return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)
    return date(day.year, 1, 1)


def previous_bucket(grain: str, start: date) -> date:
    """Start of the bucket before the one starting on `start`."""
    if grain in ("day", "week"):
        return start - timedelta(days=1 if grain == "day" else 7)
    index = start.year * 12 + start.month - 1 - {"month": 1, "quarter": 3, "year": 12}[grain]
    return date(index // 12, index % 12 + 1, 1)


def transform_label(t: Transform, v: ValidatedSpec, metric_label: str) -> str:
    if t.type == "period_over_period":
        return f"{metric_label} vs previous {v.time.grain}"
    return f"{metric_label} % of total"


def _window(partition: list[str], order: str | None) -> dict:
    spec = {"partition_by": [exp.column(c) for c in partition]}
    if order:
        spec["order"] = exp.Order(expressions=[exp.Ordered(this=exp.column(order))])
    return spec


def _transform_expression(t: Transform, v: ValidatedSpec) -> exp.Expression:
    metric = exp.column(t.metric)
    one = exp.Literal.number("1.0")
    if t.type == "pct_of_total":
        grain = [v.time.grain] if v.time and v.time.grain else []
        total = exp.Window(this=exp.Sum(this=metric.copy()), **_window(grain, None))
        return exp.Div(this=exp.Mul(this=metric, expression=one),
                       expression=exp.Nullif(this=total, expression=exp.Literal.number(0)))
    grain = v.time.grain
    window = _window(list(v.dimensions), grain)
    lag_time = exp.Window(this=exp.Anonymous(this="LAG", expressions=[exp.column(grain)]), **window)
    lag_metric = exp.Window(this=exp.Anonymous(this="LAG", expressions=[metric.copy()]), **_window(list(v.dimensions), grain))
    adjacent = exp.EQ(this=lag_time, expression=exp.Anonymous(
        this="DATE", expressions=[exp.column(grain), exp.Literal.string(_PREVIOUS[grain])]))
    change = exp.Sub(
        this=exp.Div(this=exp.Mul(this=metric, expression=one),
                     expression=exp.Nullif(this=lag_metric, expression=exp.Literal.number(0))),
        expression=exp.Literal.number(1),
    )
    return exp.Case(ifs=[exp.If(this=adjacent, true=change)])


def with_transforms(grouped: exp.Select, names: list[str], v: ValidatedSpec,
                    look_back: bool) -> tuple[exp.Select, list[tuple[str, exp.Expression]]]:
    """Wrap the grouped query (output columns `names`): window functions over its rows, then,
    if it also read the bucket before the range, keep only the buckets inside the range.
    Returns the outer SELECT (no ORDER BY / LIMIT yet) and the CTEs it reads."""
    transforms = [exp.alias_(_transform_expression(t, v), t.column) for t in v.transforms]
    ctes: list[tuple[str, exp.Expression]] = [(_BASE, grouped)]
    if not look_back:
        return exp.select(*(exp.column(n) for n in names), *transforms).from_(_BASE), ctes
    calc = exp.select(*(exp.column(n) for n in names), *transforms, exp.column(IN_RANGE)).from_(_BASE)
    ctes.append((_CALC, calc))
    shown = [*names, *(t.column for t in v.transforms)]
    outer = (exp.select(*(exp.column(n) for n in shown)).from_(_CALC)
             .where(exp.EQ(this=exp.column(IN_RANGE), expression=exp.Literal.number(1))))
    return outer, ctes
