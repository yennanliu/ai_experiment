"""NL orchestrator: request → LLM Action → validated spec → preview / answer (tech design §5).

Nothing is saved here. A preview carries the full proposed document; the
client saves it with POST/PUT /api/reports. A spec that fails validation goes
back to the LLM once with the errors; a second failure is returned to the user.
"""

from __future__ import annotations

import copy
import difflib
import secrets
from collections.abc import Callable
from datetime import date, datetime, timedelta

from pydantic import ValidationError

from llm_bi.api.models import VizSpec
from llm_bi.nl.actions import QUERY_INTENTS, Action, ActionError, parse_action, to_query_spec
from llm_bi.nl.llm_client import LLMClient, LLMInvalidOutput
from llm_bi.nl.prompt import action_schema, build_messages, build_system
from llm_bi.query_service import QueryFailed, QueryService
from llm_bi.semantic.validator import ValidationFailed, validate
from llm_bi.sql.compiler import label
from llm_bi.store.diff import diff_docs
from llm_bi.store.reports import ReportStore, StoreError
from llm_bi.store.spec_upgrades import CURRENT_SPEC_FORMAT

DEFAULT_REPORT = "My charts"


def _random_chart_id() -> str:
    return "c_" + secrets.token_hex(3)


class Orchestrator:
    def __init__(self, source, store: ReportStore, query_service: QueryService, llm: LLMClient,
                 now: Callable[[], datetime], new_chart_id: Callable[[], str] = _random_chart_id):
        self.source = source
        self.store = store
        self.queries = query_service
        self.llm = llm
        self.now = now
        self.new_chart_id = new_chart_id

    # --- entry point -------------------------------------------------------------

    def handle(self, text: str, context: dict, history: list[dict]) -> dict:
        self.source.refresh_if_changed()
        self.text = text
        report = chart = None
        if context.get("report_id"):
            report = self.store.get(context["report_id"], version=context.get("version"))
            chart = self._chart(report, context.get("chart_id"))
        act = self._ask(text, report, chart, history)
        handler = getattr(self, f"_{act.intent}")
        out = handler(act, report, chart)
        out.setdefault("message", act.message or "OK.")
        if not out["message"]:
            out["message"] = "OK."
        return {"intent": out.pop("intent", act.intent), **out}

    def _ask(self, text, report, chart, history) -> Action:
        model = self.source.model
        system, schema = build_system(model, self.now()), action_schema(model)
        repair = None
        for attempt in range(2):
            raw = self.llm.complete(system, build_messages(text, report, chart, history, repair=repair), schema)
            try:
                act = parse_action(raw)
            except ActionError as exc:
                if attempt:
                    raise LLMInvalidOutput(str(exc)) from None
                repair = (raw, exc.errors)
                continue
            errors = self._spec_errors(act)
            if not errors:
                return act
            self.queries.log.add({"status": "rejected", "row_count": None, "sql_text": None,
                                  "query_spec": act.query_spec, "duration_ms": 0, "error_code": errors[0]["code"],
                                  "error_stage": "validate", "error": errors[0]["message"],
                                  "user_text": text, "intent": act.intent})
            if attempt:
                raise QueryFailed(400, errors)
            repair = (raw, errors)
        raise AssertionError("unreachable")  # pragma: no cover

    def _spec_errors(self, act: Action) -> list[dict]:
        if act.intent not in QUERY_INTENTS or not act.query_spec:
            return []
        try:
            validate(to_query_spec(act.query_spec), self.source.model, self.now())
        except ValidationFailed as exc:
            return [e.to_dict() for e in exc.errors]
        return []

    # --- helpers -------------------------------------------------------------------

    def _run(self, spec: dict, intent: str) -> dict:
        return self.queries.run(spec, user_text=self.text, intent=intent)

    @staticmethod
    def _chart(report: dict | None, chart_id: str | None) -> dict | None:
        if not report or not chart_id:
            return None
        return next((c for c in report["doc"]["charts"] if c["id"] == chart_id), None)

    def _target_chart(self, act, report, chart):
        """The chart an update/delete is about, or a clarify/unsupported response."""
        if not report:
            return None, {"intent": "unsupported", "message": "Open a report first, then tell me which chart to change.",
                          "suggestions": []}
        found = self._chart(report, act.chart_id) or chart
        charts = report["doc"]["charts"]
        if found is None and len(charts) == 1:
            found = charts[0]
        if found is None:
            if len(charts) >= 2:
                return None, {"intent": "clarify", "message": "Which chart do you mean?",
                              "clarification": {"question": "Which chart do you mean?", "options": [c["title"] for c in charts]}}
            return None, {"intent": "unsupported", "message": "This report has no charts yet.", "suggestions": []}
        return found, None

    def _new_id(self, doc: dict | None) -> str:
        taken = {c["id"] for c in (doc or {}).get("charts", [])}
        while True:
            cid = self.new_chart_id()
            if cid not in taken:
                return cid

    @staticmethod
    def _viz(raw: dict | None, spec: dict) -> dict:
        if raw:
            try:
                return VizSpec.model_validate({k: v for k, v in raw.items() if v is not None}).model_dump(exclude_none=True)
            except ValidationError:
                pass
        if spec.get("time", {}).get("grain"):
            return {"type": "line"}
        return {"type": "bar"} if spec.get("dimensions") else {"type": "kpi"}

    def _active_reports(self) -> list[dict]:
        return self.store.list()["reports"]

    def _find_report(self, name: str | None) -> dict | None:
        if not name:
            return None
        reports = self._active_reports()
        by_lower = {r["name"].lower(): r for r in reports}
        key = name.strip().lower()
        if key in by_lower:
            return by_lower[key]
        close = difflib.get_close_matches(key, list(by_lower), n=1, cutoff=0.6)
        if close:
            return by_lower[close[0]]
        return next((r for low, r in by_lower.items() if key in low or low in key), None)

    def _preview(self, target: dict | None, before: dict | None, after: dict, changed: list[str],
                 changes: list[str] | None = None, run: bool = True, intent: str = "create_chart") -> dict:
        if changes is None:
            changes = [c["text"] for c in diff_docs(before, after)] if before else []
        results = []
        if run:
            for c in after["charts"]:
                if c["id"] in changed:
                    results.append({"chart_id": c["id"], "result": self.queries.run_chart(c, user_text=self.text, intent=intent)})
        return {"target_report_id": target["id"] if target else None,
                "base_version": target["version"] if target else None,
                "doc": after, "changed_chart_ids": changed, "changes": changes, "results": results}

    # --- intents ---------------------------------------------------------------------

    def _create_chart(self, act, report, chart):
        spec = to_query_spec(act.query_spec)
        target = report
        if target is None:
            mine = next((r for r in self._active_reports() if r["name"] == DEFAULT_REPORT), None)
            target = self.store.get(mine["id"]) if mine else None
        before = target["doc"] if target else None
        after = copy.deepcopy(before) if before else {"spec_format": CURRENT_SPEC_FORMAT, "name": DEFAULT_REPORT, "charts": []}
        cid = self._new_id(after)
        title = act.title or label("_and_".join(spec["metrics"]))
        after["charts"].append({"id": cid, "title": title, "query_spec": spec, "viz_spec": self._viz(act.viz_spec, spec)})
        changes = None if before else [f"Create report '{DEFAULT_REPORT}'", f"Added chart '{title}'"]
        preview = self._preview(target, before, after, [cid], changes, intent="create_chart")
        interp = preview["results"][0]["result"]["interpretation"]
        return {"message": f"Here's {interp[0].lower()}{interp[1:]}. Save it to {after['name']}?", "preview": preview}

    def _create_report(self, act, report, chart):
        name = (act.report_name or act.title or "New report").strip()
        if any(r["name"] == name for r in self._active_reports()):
            raise StoreError("name_taken", f"An active report is already called '{name}'.", "report_name")
        doc = {"spec_format": CURRENT_SPEC_FORMAT, "name": name, "charts": []}
        changed = []
        if act.query_spec:
            spec = to_query_spec(act.query_spec)
            cid = self._new_id(doc)
            doc["charts"].append({"id": cid, "title": act.title or label("_and_".join(spec["metrics"])),
                                  "query_spec": spec, "viz_spec": self._viz(act.viz_spec, spec)})
            changed = [cid]
        preview = self._preview(None, None, doc, changed, [f"Create report '{name}'"], intent="create_report")
        n = len(doc["charts"])
        return {"message": f"Here's a new report '{name}' with {n} chart{'s' if n != 1 else ''}. Save it?", "preview": preview}

    def _update_chart(self, act, report, chart):
        target, other = self._target_chart(act, report, chart)
        if other:
            return other
        after = copy.deepcopy(report["doc"])
        new = next(c for c in after["charts"] if c["id"] == target["id"])
        if act.query_spec:
            new["query_spec"] = to_query_spec(act.query_spec)
        if act.viz_spec:
            new["viz_spec"] = self._viz(act.viz_spec, new["query_spec"])
        if act.title:
            new["title"] = act.title
        preview = self._preview(report, report["doc"], after, [target["id"]], intent="update_chart")
        summary = "; ".join(preview["changes"]) or "No changes"
        return {"message": f"{summary}. Save it?", "preview": preview}

    def _update_report(self, act, report, chart):
        if not report:
            return {"intent": "unsupported", "message": "Open the report you want to change first.", "suggestions": []}
        after = copy.deepcopy(report["doc"])
        if act.report_name:
            name = act.report_name.strip()
            if any(r["name"] == name and r["id"] != report["id"] for r in self._active_reports()):
                raise StoreError("name_taken", f"An active report is already called '{name}'.", "report_name")
            after["name"] = name
        preview = self._preview(report, report["doc"], after, [], run=False)
        return {"message": ("; ".join(preview["changes"]) or "No changes") + ". Save it?", "preview": preview}

    def _delete_chart(self, act, report, chart):
        target, other = self._target_chart(act, report, chart)
        if other:
            return other
        return {"message": f"Remove the chart '{target['title']}' from '{report['name']}'?",
                "confirm": {"action": "delete_chart", "report_id": report["id"], "chart_id": target["id"], "name": target["title"]}}

    def _delete_report(self, act, report, chart):
        found = self._find_report(act.report_name) if act.report_name else report
        if not found:
            return self._unknown_report(act.report_name)
        return {"message": f"Delete the report '{found['name']}'? You can restore it later from Trash.",
                "confirm": {"action": "delete_report", "report_id": found["id"], "chart_id": None, "name": found["name"]}}

    def _list(self, act, report, chart):
        reports = self._active_reports()
        n = len(reports)
        return {"message": f"You have {n} report{'s' if n != 1 else ''}.", "reports": reports}

    def _open(self, act, report, chart):
        found = self._find_report(act.report_name)
        if not found:
            return self._unknown_report(act.report_name)
        return {"message": f"Opening '{found['name']}'.", "open_report_id": found["id"]}

    def _unknown_report(self, name):
        names = [r["name"] for r in self._active_reports()]
        what = f"called '{name}'" if name else "like that"
        return {"intent": "unsupported", "message": f"I can't find a report {what}. Your reports:", "suggestions": names}

    def _ask_metric(self, act, report, chart):
        result = self._run(to_query_spec(act.query_spec), "ask_metric")
        cols, rows = result["columns"], result["rows"]
        if len(rows) == 1 and len(cols) == 1 and cols[0]["role"] == "metric":
            t = result["resolved_time"]
            when = "all time"
            if t and t["start"] and t["end"]:
                when = f"{t['start']} to {(date.fromisoformat(t['end']) - timedelta(days=1)).isoformat()}"
            message = f"{cols[0]['label']}: {_number(rows[0][0], cols[0]['format'])} ({when})."
        else:
            message = f"{result['interpretation']}."
        return {"message": message, "answer": result}

    def _clarify(self, act, report, chart):
        options = [o for o in (act.options or []) if o.strip()]
        if len(options) < 2:
            return self._unsupported(act, report, chart) | {"intent": "unsupported"}
        question = act.message or "Could you be more specific?"
        return {"message": question, "clarification": {"question": question, "options": options[:6]}}

    def _unsupported(self, act, report, chart):
        model = self.source.model
        available = [m for m in model.metrics if model.is_available("metric", m)]
        suggestions = [s for s in (act.suggestions or []) if s in available]
        if not suggestions:
            words = [w.strip(",.?!").lower() for w in self.text.split()]
            suggestions = sorted({m for w in words for m in difflib.get_close_matches(w, available, n=2, cutoff=0.5)})
        return {"message": act.message or "I can't answer that with the metrics I have.",
                "suggestions": suggestions or available[:3]}


def _number(value, fmt) -> str:
    if value is None:
        return "no data"
    if isinstance(value, int) or fmt == "integer":
        return f"{round(value):,}"
    return f"{value:,.2f}"
