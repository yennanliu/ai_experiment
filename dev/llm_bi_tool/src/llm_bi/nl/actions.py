"""The Action the LLM returns, and its conversion into a contract query spec."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

Intent = Literal["create_chart", "update_chart", "delete_chart", "create_report", "update_report", "delete_report",
                 "list", "open", "ask_metric", "clarify", "unsupported"]
QUERY_INTENTS = ("create_chart", "update_chart", "create_report", "ask_metric")
NEEDS_SPEC = ("create_chart", "ask_metric")


class ActionError(Exception):
    def __init__(self, errors: list[dict]):
        super().__init__("; ".join(e["message"] for e in errors))
        self.errors = errors


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    message: str = ""
    title: str | None = None
    report_name: str | None = None
    chart_id: str | None = None
    query_spec: dict[str, Any] | None = None
    viz_spec: dict[str, Any] | None = None
    options: list[str] | None = None
    suggestions: list[str] | None = None


_BLANK_TOP = ("title", "report_name", "chart_id", "options", "suggestions")
_BLANK_VIZ = ("x", "y", "series")


def _unset(value: Any) -> Any:
    return None if value == "" or value == [] else value


def _normalize(raw: Any) -> Any:
    """The output schema uses "" / [] for "not set" (see prompt.action_schema): map them to None."""
    if not isinstance(raw, dict):
        return raw
    out = {k: (_unset(v) if k in _BLANK_TOP else v) for k, v in raw.items()}
    if isinstance(out.get("viz_spec"), dict):
        out["viz_spec"] = {k: (_unset(v) if k in _BLANK_VIZ else v) for k, v in out["viz_spec"].items()}
    return out


def parse_action(raw: Any) -> Action:
    raw = _normalize(raw)
    try:
        act = Action.model_validate(raw)
    except ValidationError as exc:
        raise ActionError([
            {"stage": "llm", "code": "invalid_shape", "message": e["msg"], "suggestions": [],
             "path": ".".join(str(p) for p in e["loc"]) or None}
            for e in exc.errors()
        ]) from None
    if act.intent in NEEDS_SPEC and not act.query_spec:
        raise ActionError([{"stage": "llm", "code": "invalid_shape", "message": f"{act.intent} needs a query_spec",
                            "suggestions": [], "path": "query_spec"}])
    return act


def to_query_spec(qs: dict) -> dict:
    """LLM shape (every key present, nulls for unused) → contract query spec (unused keys left out)."""
    out: dict = {"metrics": list(qs.get("metrics") or [])}
    if qs.get("dimensions"):
        out["dimensions"] = list(qs["dimensions"])
    t = qs.get("time")
    if t:
        time: dict = {}
        if t.get("grain"):
            time["grain"] = t["grain"]
        if t.get("start") and t.get("end"):
            time["range"] = {"start": t["start"], "end": t["end"]}
        elif t.get("range"):
            time["range"] = t["range"]
        if time:
            out["time"] = time
    filters = []
    for f in qs.get("filters") or []:
        item = {"field": f["field"], "op": f["op"]}
        if f.get("values") and f["op"] not in ("is_null", "is_not_null"):
            item["values"] = list(f["values"])
        filters.append(item)
    if filters:
        out["filters"] = filters
    if qs.get("sort"):
        out["sort"] = [{"field": s["field"], "dir": s["dir"]} for s in qs["sort"]]
    if qs.get("limit") is not None:
        out["limit"] = qs["limit"]
    if qs.get("transforms"):
        out["transforms"] = [{"type": t["type"], "metric": t["metric"]} for t in qs["transforms"]]
    return out
