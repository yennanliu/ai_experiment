"""Prompt and output schema for the LLM (tech design §2 NL Orchestrator).

The prompt carries the metric catalog (names, descriptions, aliases, sampled
dimension values), the open report/chart specs and recent turns. It never
carries data rows. The output schema enumerates the model's names so the LLM
can only pick metrics and dimensions that exist.
"""

from __future__ import annotations

import json
from datetime import datetime

from llm_bi.semantic.dates import KEYWORDS_HELP
from llm_bi.semantic.spec import QuerySpec

INTENTS = ["create_chart", "update_chart", "delete_chart", "create_report", "update_report", "delete_report",
           "list", "open", "ask_metric", "clarify", "unsupported"]
VIZ_TYPES = ["line", "bar", "pie", "table", "kpi"]
MAX_TURNS = 8

RULES = """\
You turn a user's request into ONE JSON action for an analytics app. You never write SQL.

Intents:
- ask_metric: a question whose answer is ONE number ("how many orders last week?"): no dimensions, no time grain. Needs query_spec.
- create_chart: a chart to add to the open report (or to the user's default report). Needs query_spec, title, viz_spec.
  Anything broken down by a dimension or over time ("by region", "each status", "per month", "top 5 ...") is create_chart, even when asked as a question.
- update_chart: change the current chart. Return the COMPLETE updated query_spec (start from the current one) and/or viz_spec/title.
- delete_chart: remove a chart (chart_id). create_report: a new report (report_name; optionally one chart via query_spec/title/viz_spec).
- update_report: rename the open report (report_name = new name). delete_report: delete a report (report_name, or the open one).
- list: list reports. open: open a report by name (report_name).
- clarify: the request is ambiguous; message = the question, options = 2-4 short choices.
- unsupported: nothing in the catalog can answer it; message says so, suggestions = closest metric names.

Query spec rules:
- Use only the metric and dimension names below (aliases are fine). At most 2 dimensions.
- time.grain buckets the results (day/week/month/quarter/year); null for a single total.
- time.range is a keyword: {keywords}. For exact dates set start and end (end is EXCLUSIVE) and range "".
- Filters: field is a dimension; values must use the listed values where values are listed.
  A word that matches a listed value ("large orders", "refunded orders") is that filter: use it, don't ask.
- Add only what the user asked for: no time range, grain, sort or limit they didn't mention. No time words = all time (time null).
- "top N" = sort desc by the metric + limit N. Share of total = transform pct_of_total; change vs previous period = period_over_period (needs a time grain).
- Put "" in every text field you don't use, [] in every unused list, null elsewhere.

viz_spec: line for trends over time, bar for comparing categories, pie for shares of a whole, kpi for a single number, table otherwise.
"""


def _metric_line(m, model) -> str:
    bits = [f"- {m.name}: {m.description}".rstrip(": ")]
    if m.aliases:
        bits.append(f"(aliases: {', '.join(m.aliases)})")
    if m.format:
        bits.append(f"[{m.format}]")
    if not model.is_available("metric", m.name):
        bits.append(f"(unavailable, do not use: {model.unavailable_reason('metric', m.name)})")
    return " ".join(bits)


def _dimension_line(d, model) -> str:
    bits = [f"- {d.name} ({d.type or 'string'}): {d.description}".rstrip(": ")]
    if d.aliases:
        bits.append(f"(aliases: {', '.join(d.aliases)})")
    if d.values:
        bits.append(f"values: {', '.join(d.values[:50])}")
    if not model.is_available("dimension", d.name):
        bits.append(f"(unavailable, do not use: {model.unavailable_reason('dimension', d.name)})")
    return " ".join(bits)


def build_system(model, now: datetime) -> str:
    metrics = "\n".join(_metric_line(m, model) for m in model.metrics.values())
    dims = "\n".join(_dimension_line(d, model) for d in model.dimensions.values())
    return (
        RULES.format(keywords=KEYWORDS_HELP)
        + f"\nToday is {now.date().isoformat()} ({now.strftime('%A')}).\n"
        + f"\nMetrics:\n{metrics}\n\nDimensions:\n{dims}\n"
    )


def _context(report: dict | None, chart: dict | None) -> str:
    if not report:
        return "No report is open."
    charts = [{k: c[k] for k in ("id", "title", "query_spec", "viz_spec")} for c in report["doc"]["charts"]]
    out = f"Open report: {report['name']} (id {report['id']}, version {report['version']})\nCharts: {json.dumps(charts)}"
    if chart:
        out += f"\nCurrent chart: {chart['id']} {json.dumps({k: chart[k] for k in ('title', 'query_spec', 'viz_spec')})}"
    return out


def build_messages(text: str, report: dict | None, chart: dict | None, history: list[dict],
                   repair: tuple[dict, list[dict]] | None = None) -> list[dict]:
    turns = [{"role": h["role"], "content": h["text"]} for h in history[-MAX_TURNS:]]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    turns.append({"role": "user", "content": f"{_context(report, chart)}\n\nRequest: {text}"})
    if repair:
        previous, errors = repair
        lines = []
        for e in errors:
            hint = f" (did you mean: {', '.join(e['suggestions'])})" if e.get("suggestions") else ""
            lines.append(f"- {e['code']} at {e.get('path') or '(top)'}: {e['message']}{hint}")
        turns.append({"role": "assistant", "content": json.dumps(previous)})
        turns.append({"role": "user", "content": "That action was rejected:\n" + "\n".join(lines)
                      + "\nReturn a corrected action. If the request can't be answered with this catalog, use unsupported."})
    return turns


# --- output schema -----------------------------------------------------------------


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def _enum(values: list[str]) -> dict:
    return {"type": "string", "enum": values} if values else {"type": "string"}


# The API compiles the schema into a grammar and refuses more than 16 union-typed
# (nullable / anyOf) parameters, so optional strings use "" and optional lists []
# for "not set"; parse_action turns those back into None.
MAX_UNION_PARAMS = 16


def action_schema(model) -> dict:
    metrics = [n for m in model.metrics.values() if model.is_available("metric", m.name) for n in (m.name, *m.aliases)]
    dims = [n for d in model.dimensions.values() if model.is_available("dimension", d.name) for n in (d.name, *d.aliases)]
    strings = {"type": "array", "items": {"type": "string"}}
    query_spec = _obj({
        "metrics": {"type": "array", "items": _enum(metrics)},
        "dimensions": {"type": "array", "items": _enum(dims)},
        "time": _nullable(_obj({
            "grain": _nullable(_enum(list(QuerySpec.GRAINS))),
            "range": {"type": "string"},
            "start": {"type": "string"},
            "end": {"type": "string"},
        })),
        "filters": {"type": "array", "items": _obj({
            "field": _enum(dims),
            "op": _enum(list(QuerySpec.OPS)),
            "values": _nullable({"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "number"}]}}),
        })},
        "sort": {"type": "array", "items": _obj({"field": {"type": "string"}, "dir": _enum(["asc", "desc"])})},
        "limit": _nullable({"type": "integer"}),
        "transforms": {"type": "array", "items": _obj({"type": _enum(list(QuerySpec.TRANSFORMS)), "metric": _enum(metrics)})},
    })
    viz_spec = _obj({
        "type": _enum(VIZ_TYPES),
        "x": {"type": "string"},
        "y": strings,
        "series": {"type": "string"},
        "stacked": _nullable({"type": "boolean"}),
        "compare": _nullable(_enum(["period_over_period"])),
    })
    return _obj({
        "intent": _enum(INTENTS),
        "message": {"type": "string"},
        "title": {"type": "string"},
        "report_name": {"type": "string"},
        "chart_id": {"type": "string"},
        "query_spec": _nullable(query_spec),
        "viz_spec": _nullable(viz_spec),
        "options": strings,
        "suggestions": strings,
    })
