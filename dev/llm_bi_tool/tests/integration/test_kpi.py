"""B8: a KPI chart with compare = period_over_period shows current value + change vs previous period."""

import pytest

from llm_bi.api.reports import effective_spec
from tests.api.harness import make_client, setup_state

AOV_KPI = {"metrics": ["aov"], "time": {"grain": "month", "range": "this_month"}}


def test_effective_spec_adds_the_comparison():
    chart = {"query_spec": AOV_KPI, "viz_spec": {"type": "kpi", "compare": "period_over_period"}}
    assert effective_spec(chart)["transforms"] == [{"type": "period_over_period", "metric": "aov"}]
    assert "transforms" not in AOV_KPI                                      # stored chart untouched


def test_effective_spec_leaves_other_charts_alone():
    for chart in ({"query_spec": AOV_KPI, "viz_spec": {"type": "kpi"}},
                  {"query_spec": {"metrics": ["aov"]}, "viz_spec": {"type": "kpi", "compare": "period_over_period"}},
                  {"query_spec": {**AOV_KPI, "transforms": [{"type": "period_over_period", "metric": "aov"}]},
                   "viz_spec": {"type": "kpi", "compare": "period_over_period"}}):
        assert effective_spec(chart).get("transforms", []) == chart["query_spec"].get("transforms", [])


def test_report_data_kpi_tile(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path)
    setup_state(client, "history")
    kpi = client.get("/api/reports/1/data").json()["charts"][1]["result"]
    assert [c["name"] for c in kpi["columns"]] == ["month", "aov", "aov_pop_change"]
    # Dec 2026 so far: order 20 (410); Nov: orders 17, 19 → (2000 + 330) / 2 = 1165
    [[month, aov, change]] = kpi["rows"]
    assert (month, aov) == ("2026-12-01", 410)
    assert change == pytest.approx(410 / 1165 - 1)
    assert kpi["spec"]["transforms"] == [{"type": "period_over_period", "metric": "aov"}]


def test_errors_about_the_added_comparison_are_left_out(tmp_path, fixture_db_path):
    client = make_client(tmp_path, fixture_db_path)
    setup_state(client, "failing_chart")
    body = client.get("/api/reports/1/data").json()
    failing = next(c for c in body["charts"] if "error" in c)
    assert [e["code"] for e in failing["error"]["errors"]] == ["metric_unavailable"]
