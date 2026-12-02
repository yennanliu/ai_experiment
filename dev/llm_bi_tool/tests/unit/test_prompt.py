"""B7: the prompt carries the catalog and context, never data rows; the output schema pins names."""

import json

import pytest

from llm_bi.nl.prompt import action_schema, build_messages, build_system
from tests.api.harness import NOW, make_client, services, setup_state


@pytest.fixture
def svc(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path)
    setup_state(client, "history")
    return services(client)


def test_system_prompt_has_catalog_and_rules(svc):
    system = build_system(svc.source.model, NOW)
    for name in ("revenue", "order_count", "aov", "region", "status", "price_band"):
        assert name in system
    assert "Sum of paid order amounts, in TWD" in system          # descriptions
    assert "sales" in system                                       # aliases
    assert "East" in system and "North" in system                  # sampled dimension values
    assert "2026-12-02" in system                                  # today, for relative dates
    assert "last_N_days" in system                                 # range keywords
    assert "discount_total" in system and "unavailable" in system  # unavailable items, marked


def test_no_data_rows_reach_the_llm(svc):
    report = svc.store.get(1)
    system = build_system(svc.source.model, NOW)
    msgs = build_messages("revenue by region", report=report, chart=report["doc"]["charts"][0],
                          history=[{"role": "user", "text": "hi"}, {"role": "assistant", "text": "hello"}])
    text = system + json.dumps(msgs)
    for row_value in ("Alice", "Bob", "Carol", "Widget", "Gizmo", "1999.99", "2500"):   # customers, products, amounts
        assert row_value not in text


def test_messages_carry_context_and_recent_turns(svc):
    report = svc.store.get(1)
    chart = report["doc"]["charts"][0]
    msgs = build_messages("only show North", report=report, chart=chart,
                          history=[{"role": "user", "text": "make it a line chart"}, {"role": "assistant", "text": "Done."}])
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    last = msgs[-1]["content"]
    assert "only show North" in last
    assert "Sales Overview" in last and '"c_7f3a"' in last and '"c_91b0"' in last
    assert "Current chart: c_7f3a" in last and '"region"' in last


def test_history_is_capped_and_starts_with_user(svc):
    history = [{"role": "assistant", "text": "x"}] + [{"role": r, "text": str(i)} for i in range(30) for r in ("user", "assistant")]
    msgs = build_messages("q", report=None, chart=None, history=history)
    assert msgs[0]["role"] == "user" and len(msgs) <= 11
    assert "No report is open." in msgs[-1]["content"]


def test_repair_message_lists_errors(svc):
    msgs = build_messages("profit", report=None, chart=None, history=[],
                          repair=({"intent": "ask_metric"}, [{"code": "unknown_metric", "message": "There is no metric called 'profit'.", "path": "metrics[0]", "suggestions": ["revenue"]}]))
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert "unknown_metric" in msgs[-1]["content"] and "metrics[0]" in msgs[-1]["content"]


def test_schema_enumerates_names(svc):
    schema = action_schema(svc.source.model)
    qs = schema["properties"]["query_spec"]["anyOf"][0]
    metrics = qs["properties"]["metrics"]["items"]["enum"]
    assert {"revenue", "sales", "aov"} <= set(metrics)       # names and aliases
    assert "discount_total" not in metrics                    # unavailable metrics are not offered
    dims = qs["properties"]["dimensions"]["items"]["enum"]
    assert "region" in dims and "revenue" not in dims
    filt = qs["properties"]["filters"]["items"]["properties"]["field"]["enum"]
    assert filt == dims
    assert set(schema["properties"]["intent"]["enum"]) == {
        "create_chart", "update_chart", "delete_chart", "create_report", "update_report", "delete_report",
        "list", "open", "ask_metric", "clarify", "unsupported"}


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_schema_is_strict_everywhere(svc):
    """Structured outputs need every object closed and every property listed as required."""
    for node in _walk(action_schema(svc.source.model)):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])


def _union_params(schema) -> int:
    """Parameters the API counts as unions: anyOf, or a list of types."""
    if isinstance(schema, dict):
        own = 1 if ("anyOf" in schema or isinstance(schema.get("type"), list)) else 0
        return own + sum(_union_params(v) for v in schema.values())
    if isinstance(schema, list):
        return sum(_union_params(v) for v in schema)
    return 0


def test_schema_stays_under_the_union_limit(svc):
    # The API answers 400 "too many parameters with union types" above 16 (found in the real-LLM e2e run).
    from llm_bi.nl.prompt import MAX_UNION_PARAMS

    assert _union_params(action_schema(svc.source.model)) <= MAX_UNION_PARAMS
