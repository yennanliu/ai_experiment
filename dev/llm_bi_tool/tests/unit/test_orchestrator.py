"""B7: the NL orchestrator with a scripted (fake) LLM."""

import pytest

from llm_bi.nl.llm_client import FakeClient, LLMInvalidOutput, LLMUnavailable
from llm_bi.nl.orchestrator import Orchestrator
from llm_bi.query_service import QueryFailed
from llm_bi.store.reports import StoreError
from tests.api.harness import make_client, services, setup_state
from tests.contract_helpers import validate_against
from tests.nl_helpers import action, qs


@pytest.fixture
def svc(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path)
    setup_state(client, "history")
    return services(client)


def run(svc, script, text="q", context=None, history=None):
    llm = FakeClient(script)
    ids = iter(["c_n001", "c_n002", "c_n003"])
    orch = Orchestrator(svc.source, svc.store, svc.query_service, llm, svc.now, new_chart_id=lambda: next(ids))
    out = orch.handle(text, context or {}, history or [])
    validate_against("chat_response", out)
    return out, llm


CTX = {"report_id": 1, "version": 3, "chart_id": None}


# --- intents -----------------------------------------------------------------


def test_create_chart_adds_to_open_report(svc):
    out, _ = run(svc, [action("create_chart", title="Revenue by status",
                              query_spec=qs(["revenue"], ["status"]), viz_spec={"type": "bar", "x": "status", "y": ["revenue"]})],
                 context=CTX)
    p = out["preview"]
    assert out["intent"] == "create_chart"
    assert (p["target_report_id"], p["base_version"], p["changed_chart_ids"]) == (1, 3, ["c_n001"])
    assert [c["id"] for c in p["doc"]["charts"]] == ["c_7f3a", "c_91b0", "c_n001"]
    assert p["doc"]["charts"][2]["query_spec"] == {"metrics": ["revenue"], "dimensions": ["status"]}
    assert [r["chart_id"] for r in p["results"]] == ["c_n001"] and p["results"][0]["result"]["row_count"] == 3
    assert p["changes"] == ["Added chart 'Revenue by status'"]
    assert "Sales Overview" in out["message"]
    assert svc.store.get(1)["current_version"] == 3          # nothing saved


def test_create_chart_without_report_goes_to_my_charts(svc):
    out, _ = run(svc, [action("create_chart", title="Orders", query_spec=qs(["order_count"]))])
    p = out["preview"]
    assert (p["target_report_id"], p["doc"]["name"]) == (2, "My charts")
    assert p["doc"]["charts"][0]["viz_spec"] == {"type": "kpi"}     # default viz for a single number


def test_create_chart_creates_my_charts_when_missing(svc):
    svc.store.delete(2)
    out, _ = run(svc, [action("create_chart", title="Rev", query_spec=qs(["revenue"], grain="month"))])
    p = out["preview"]
    assert (p["target_report_id"], p["base_version"], p["doc"]["name"]) == (None, None, "My charts")
    assert p["doc"]["charts"][0]["viz_spec"]["type"] == "line"


def test_create_report(svc):
    out, _ = run(svc, [action("create_report", report_name="Weekly Ops", title="Orders last week",
                              query_spec=qs(["order_count"], range="last_1_weeks"), viz_spec={"type": "kpi"})])
    p = out["preview"]
    assert (p["target_report_id"], p["base_version"]) == (None, None)
    assert p["doc"]["name"] == "Weekly Ops" and p["changes"] == ["Create report 'Weekly Ops'"]
    assert p["doc"]["charts"][0]["query_spec"] == {"metrics": ["order_count"], "time": {"range": "last_1_weeks"}}


def test_create_report_with_a_taken_name_is_a_conflict(svc):
    with pytest.raises(StoreError) as e:
        run(svc, [action("create_report", report_name="Sales Overview")])
    assert e.value.code == "name_taken"


def test_update_chart_gets_current_spec_and_applies_patch(svc):
    patched = qs(["revenue"], ["region"], grain="month", range="last_3_months",
                 filters=[{"field": "region", "op": "=", "values": ["North"]}])
    out, llm = run(svc, [action("update_chart", query_spec=patched)], text="only show North",
                   context={**CTX, "chart_id": "c_7f3a"})
    assert '"range": "last_3_months"' in llm.calls[0]["messages"][-1]["content"]   # current spec was sent
    p = out["preview"]
    chart = p["doc"]["charts"][0]
    assert chart["query_spec"]["filters"] == [{"field": "region", "op": "=", "values": ["North"]}]
    assert chart["viz_spec"]["type"] == "line"          # viz kept when the patch has none
    assert p["changed_chart_ids"] == ["c_7f3a"] and p["changes"] == ["Chart 'Revenue by region': filters changed"]
    assert [r["chart_id"] for r in p["results"]] == ["c_7f3a"]


def test_update_chart_needs_a_target(svc):
    out, _ = run(svc, [action("update_chart", query_spec=qs(["revenue"]))], context=CTX)
    assert out["intent"] == "clarify"
    assert out["clarification"]["options"] == ["Revenue by region", "Average order value"]


def test_update_chart_without_report(svc):
    out, _ = run(svc, [action("update_chart", query_spec=qs(["revenue"]))])
    assert out["intent"] == "unsupported" and "Open a report" in out["message"]


def test_update_report_rename(svc):
    out, _ = run(svc, [action("update_report", report_name="Sales")], context=CTX)
    p = out["preview"]
    assert p["doc"]["name"] == "Sales" and p["results"] == [] and p["changes"] == ["Renamed 'Sales Overview' → 'Sales'"]


def test_delete_needs_confirmation(svc):
    out, _ = run(svc, [action("delete_report")], context=CTX)
    assert out["confirm"] == {"action": "delete_report", "report_id": 1, "chart_id": None, "name": "Sales Overview"}
    out, _ = run(svc, [action("delete_chart", chart_id="c_91b0")], context=CTX)
    assert out["confirm"] == {"action": "delete_chart", "report_id": 1, "chart_id": "c_91b0", "name": "Average order value"}
    assert svc.store.get(1)["deleted_at"] is None     # nothing deleted


def test_delete_report_by_name(svc):
    out, _ = run(svc, [action("delete_report", report_name="my charts")])
    assert out["confirm"]["report_id"] == 2


def test_list_and_open(svc):
    out, _ = run(svc, [action("list")])
    assert [r["id"] for r in out["reports"]] == [1, 2] and out["message"] == "You have 2 reports."
    out, _ = run(svc, [action("open", report_name="sales overvew")])     # typo tolerated
    assert out["open_report_id"] == 1
    out, _ = run(svc, [action("open", report_name="Finance")])
    assert out["intent"] == "unsupported" and out["suggestions"] == ["Sales Overview", "My charts"]


def test_ask_metric_answers_with_a_result(svc):
    out, _ = run(svc, [action("ask_metric", query_spec=qs(["order_count"], range="last_week"))])
    assert out["answer"]["rows"] == [[0]]
    assert out["message"] == "Order count: 0 (2026-11-23 to 2026-11-29)."
    out, _ = run(svc, [action("ask_metric", query_spec=qs(["revenue"]))])
    assert out["message"] == "Revenue: 10,464.99 (all time)."
    out, _ = run(svc, [action("ask_metric", query_spec=qs(["revenue"], ["region"]))])
    assert out["message"].startswith("Revenue by region")


def test_clarify_and_unsupported(svc):
    out, _ = run(svc, [action("clarify", message="Which measure of sales?", options=["Revenue", "Order count"])])
    assert out["clarification"] == {"question": "Which measure of sales?", "options": ["Revenue", "Order count"]}
    out, _ = run(svc, [action("clarify", message="Which?", options=["only one"])])
    assert out["intent"] == "unsupported"                        # a clarification needs >= 2 options
    out, _ = run(svc, [action("unsupported", message="No NPS metric.", suggestions=["order_count", "nps", "revenue"])])
    assert out["suggestions"] == ["order_count", "revenue"]       # unknown names dropped
    out, _ = run(svc, [action("unsupported", message="No NPS metric.")])
    assert out["suggestions"] and set(out["suggestions"]) <= set(svc.source.model.metrics)


# --- repair loop ---------------------------------------------------------------


def test_invalid_spec_gets_one_repair_call(svc):
    bad = action("ask_metric", query_spec=qs(["profit"]))
    good = action("ask_metric", query_spec=qs(["revenue"]))
    out, llm = run(svc, [bad, good], text="profit")
    assert out["intent"] == "ask_metric" and len(llm.calls) == 2
    repair = llm.calls[1]["messages"][-1]["content"]
    assert "unknown_metric" in repair and "metrics[0]" in repair


def test_invalid_twice_is_an_error_without_a_third_call(svc):
    bad = action("ask_metric", query_spec=qs(["profit_margin"], grain="month"))
    with pytest.raises(QueryFailed) as e:
        run(svc, [bad, bad, bad], text="profit margin by month")
    assert e.value.http_status == 400
    [err] = e.value.errors
    assert (err["code"], err["path"]) == ("unknown_metric", "metrics[0]")
    assert err["suggestions"]


def test_invalid_twice_records_one_log_row_per_attempt(svc):
    bad = action("ask_metric", query_spec=qs(["profit"]))
    with pytest.raises(QueryFailed):
        run(svc, [bad, bad], text="profit")
    rows = svc.query_log.recent(2)
    assert [(r["status"], r["user_text"], r["intent"]) for r in rows] == [("rejected", "profit", "ask_metric")] * 2


def test_malformed_action_is_repaired_then_rejected(svc):
    out, llm = run(svc, [{"intent": "dance"}, action("list")])
    assert out["intent"] == "list" and len(llm.calls) == 2
    with pytest.raises(LLMInvalidOutput) as e:
        run(svc, [{"intent": "dance"}, {"nope": 1}])
    assert e.value.to_dict()["errors"][0]["code"] == "llm_invalid_output"


def test_llm_unavailable(svc):
    with pytest.raises(LLMUnavailable) as e:
        run(svc, [LLMUnavailable("timeout")])
    err = e.value.to_dict()["errors"][0]
    assert (err["stage"], err["code"]) == ("llm", "llm_unavailable")


def test_unknown_report_in_context(svc):
    with pytest.raises(StoreError) as e:
        run(svc, [action("list")], context={"report_id": 99})
    assert e.value.code == "report_not_found"


def test_successful_queries_are_logged_with_user_text(svc):
    run(svc, [action("ask_metric", query_spec=qs(["revenue"]))], text="total revenue?")
    [row] = svc.query_log.recent(1)
    assert (row["status"], row["user_text"], row["intent"]) == ("ok", "total revenue?", "ask_metric")
