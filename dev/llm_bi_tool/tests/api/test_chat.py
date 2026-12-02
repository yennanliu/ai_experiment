"""B7: every contract example for POST /api/chat, with a scripted LLM."""

import json
from pathlib import Path

import pytest

from llm_bi.nl.llm_client import FakeClient, LLMUnavailable
from tests.api.harness import make_client, setup_state
from tests.contract_helpers import validate_against
from tests.nl_helpers import action, qs

EXAMPLES = sorted((Path(__file__).resolve().parents[2] / "contract" / "examples" / "post_chat").glob("*.json"))

SCRIPTS = {
    "ask_metric": [action("ask_metric", query_spec=qs(["order_count"], range="last_week"))],
    "clarify": [action("clarify", message="Which measure of sales do you mean?",
                       options=["Revenue", "Order count", "Average order value"])],
    "create_chart_preview": [action("create_chart", title="Monthly revenue by region",
                                    query_spec=qs(["revenue"], ["region"], grain="month", range="last_3_months"),
                                    viz_spec={"type": "bar", "x": "month", "y": ["revenue"], "series": "region"})],
    "create_report_preview": [action("create_report", report_name="Weekly Ops", title="Orders last week",
                                     query_spec=qs(["order_count"], range="last_1_weeks"), viz_spec={"type": "kpi"})],
    "delete_needs_confirm": [action("delete_report")],
    "err_llm_unavailable": [LLMUnavailable("connection refused")],
    "err_unknown_metric_after_repair": [action("create_chart", title="Profit margin", query_spec=qs(["profit_margin"], grain="month"))] * 2,
    "list": [action("list")],
    "open": [action("open", report_name="sales overview")],
    "unsupported": [action("unsupported", message="I don't have an NPS metric yet. These are the closest metrics I have:",
                           suggestions=["order_count", "revenue"])],
    "update_chart_preview": [action("update_chart", query_spec=qs(
        ["revenue"], ["region"], grain="month", range="last_3_months",
        filters=[{"field": "region", "op": "=", "values": ["North"]}]))],
}


def test_every_example_is_scripted():
    assert {p.stem for p in EXAMPLES} == set(SCRIPTS)


def key_fields(body):
    out = {"intent": body["intent"]}
    if "preview" in body:
        p = body["preview"]
        changed = set(p["changed_chart_ids"])
        out["preview"] = (p["target_report_id"], p["base_version"], p["doc"]["name"], len(p["doc"]["charts"]),
                          len(changed), [c["query_spec"] for c in p["doc"]["charts"] if c["id"] in changed],
                          [c["viz_spec"]["type"] for c in p["doc"]["charts"]], [r["chart_id"] in changed for r in p["results"]])
    if "answer" in body:
        out["answer"] = (body["answer"]["spec"], [c["name"] for c in body["answer"]["columns"]])
    for k in ("clarification", "suggestions", "confirm", "open_report_id"):
        if k in body:
            out[k] = body[k]
    if "reports" in body:
        out["reports"] = [(r["id"], r["name"]) for r in body["reports"]]
    return out


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_chat_example(path, tmp_path, fixture_db_path):
    example = json.loads(path.read_text())
    llm = FakeClient(SCRIPTS[path.stem])
    client = make_client(tmp_path, fixture_db_path, llm=llm)
    setup_state(client, "history")
    resp = client.post("/api/chat", json=example["request"]["body"])
    assert resp.status_code == example["status"], resp.text
    body = resp.json()
    if resp.status_code >= 400:
        validate_against("error", body)
        expected = example["response"]
        assert [(e["stage"], e["code"], e["path"]) for e in body["errors"]] == \
               [(e["stage"], e["code"], e["path"]) for e in expected["errors"]]
        if path.stem == "err_unknown_metric_after_repair":
            assert len(llm.calls) == 2
        return
    validate_against("chat_response", body)
    assert key_fields(body) == key_fields(example["response"])


def test_chat_never_saves(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path, llm=FakeClient(SCRIPTS["create_chart_preview"]))
    setup_state(client, "history")
    before = client.get("/api/reports/1/versions").json()
    client.post("/api/chat", json={"text": "monthly revenue by region", "context": {"report_id": 1, "version": 3}})
    assert client.get("/api/reports/1/versions").json() == before


def test_chat_malformed_request(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path, llm=FakeClient([]))
    for body in ({}, {"text": ""}, {"text": "x", "context": {"chart_id": "bad"}}, {"text": "x", "extra": 1}):
        resp = client.post("/api/chat", json=body)
        assert resp.status_code == 422 and resp.json()["errors"][0]["code"] == "malformed_request"


def test_invalid_llm_output_is_502(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path, llm=FakeClient([{"bad": 1}, {"bad": 2}]))
    resp = client.post("/api/chat", json={"text": "x"})
    assert resp.status_code == 502
    validate_against("error", resp.json())
    assert resp.json()["errors"][0]["code"] == "llm_invalid_output"
