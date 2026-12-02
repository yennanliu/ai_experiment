"""B7: LLM action parsing and conversion to a contract query spec."""

import pytest

from llm_bi.nl.actions import ActionError, parse_action, to_query_spec
from tests.nl_helpers import action, qs


def test_full_conversion():
    spec = to_query_spec(qs(
        ["revenue"], ["region"], grain="month", start="2026-01-01", end="2026-02-01",
        filters=[{"field": "region", "op": "is_null", "values": []},
                 {"field": "status", "op": "in", "values": ["paid"]},
                 {"field": "order_amount", "op": ">", "values": None}],
        sort=[{"field": "revenue", "dir": "desc"}], limit=5,
        transforms=[{"type": "pct_of_total", "metric": "revenue"}]))
    assert spec == {
        "metrics": ["revenue"], "dimensions": ["region"],
        "time": {"grain": "month", "range": {"start": "2026-01-01", "end": "2026-02-01"}},
        "filters": [{"field": "region", "op": "is_null"}, {"field": "status", "op": "in", "values": ["paid"]},
                    {"field": "order_amount", "op": ">"}],
        "sort": [{"field": "revenue", "dir": "desc"}], "limit": 5,
        "transforms": [{"type": "pct_of_total", "metric": "revenue"}],
    }


def test_minimal_and_empty_time():
    assert to_query_spec(qs(["revenue"])) == {"metrics": ["revenue"]}
    assert to_query_spec({**qs(["revenue"]), "time": {"grain": None, "range": None, "start": None, "end": None}}) == {"metrics": ["revenue"]}
    assert to_query_spec(qs(["revenue"], range="last_week")) == {"metrics": ["revenue"], "time": {"range": "last_week"}}


@pytest.mark.parametrize("raw", [{"intent": "dance"}, {"intent": "list", "extra": 1}, "text", action("ask_metric")])
def test_bad_actions(raw):
    with pytest.raises(ActionError) as e:
        parse_action(raw)
    assert e.value.errors and all(err["code"] == "invalid_shape" for err in e.value.errors)


def test_missing_keys_default_to_null():
    act = parse_action({"intent": "list"})
    assert act.message == "" and act.query_spec is None


def test_blank_strings_and_empty_lists_mean_not_set():
    act = parse_action({"intent": "create_chart", "message": "ok", "title": "", "report_name": "", "chart_id": "",
                        "options": [], "suggestions": [],
                        "query_spec": qs(["revenue"], grain="month", range="", start="", end=""),
                        "viz_spec": {"type": "line", "x": "", "y": [], "series": "", "stacked": None, "compare": None}})
    assert (act.title, act.report_name, act.chart_id, act.options, act.suggestions) == (None,) * 5
    assert act.viz_spec == {"type": "line", "x": None, "y": None, "series": None, "stacked": None, "compare": None}
    assert to_query_spec(act.query_spec) == {"metrics": ["revenue"], "time": {"grain": "month"}}
