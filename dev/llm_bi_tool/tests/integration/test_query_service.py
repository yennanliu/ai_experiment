"""B4: query service = validate → compile → guard → execute → checks → interpretation."""

import datetime as dt
from pathlib import Path

import pytest

from llm_bi.query_service import ListQueryLog, QueryFailed, QueryService
from llm_bi.semantic import load_model
from llm_bi.sql.executor import DataSource, QueryTimeout
from tests.contract_helpers import validate_against

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))


@pytest.fixture
def log():
    return ListQueryLog()


@pytest.fixture
def service(fixture_db_path, log):
    return QueryService(DataSource(fixture_db_path, load_model(FIXTURES / "model.yaml")), now=lambda: NOW, log=log)


def test_result_matches_contract(service):
    result = service.run({"metrics": ["revenue"], "dimensions": ["region"], "time": {"grain": "month", "range": "last_3_months"}})
    validate_against("query_result", result)
    assert result["spec"]["time"]["range"] == {"start": "2026-09-01", "end": "2026-12-01"}
    assert result["resolved_time"] == {"start": "2026-09-01", "end": "2026-12-01", "grain": "month"}
    assert result["params"] == {"start": "2026-09-01", "end": "2026-12-01"}
    assert result["as_of"] == NOW.isoformat()
    assert [c["name"] for c in result["columns"]] == ["month", "region", "revenue"]
    assert result["row_count"] == len(result["rows"])
    assert result["warnings"] == []


def test_numbers(service):
    result = service.run({"metrics": ["revenue", "order_count"]})
    assert result["rows"][0][0] == pytest.approx(10464.99)
    assert result["rows"][0][1] == 17


def test_metrics_used_show_definitions(service):
    result = service.run({"metrics": ["sales", "aov"]})
    used = {m["name"]: m for m in result["metrics_used"]}
    assert used["revenue"]["sql"] == "SUM(orders.amount) WHERE orders.status = 'paid'"
    assert used["revenue"]["description"] == "Sum of paid order amounts, in TWD"
    assert used["aov"]["sql"] == "revenue / order_count"
    assert list(used) == ["revenue", "aov"]


@pytest.mark.parametrize(
    "spec, text",
    [
        ({"metrics": ["revenue"]}, "Revenue, all time"),
        ({"metrics": ["revenue", "order_count"], "dimensions": ["region"], "time": {"grain": "month", "range": "last_3_months"}},
         "Revenue and order count by month and region, 2026-09-01 to 2026-11-30"),
        ({"metrics": ["revenue"], "filters": [{"field": "region", "op": "in", "values": ["east", "South"]}], "time": {"range": "last_week"}},
         "Revenue, region in (East, South), 2026-11-23 to 2026-11-29"),
        ({"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "between", "values": [100, 500]}, {"field": "region", "op": "is_null"}]},
         "Revenue, order amount between 100 and 500, region is empty, all time"),
        ({"metrics": ["aov"], "time": {"grain": "year"}, "dimensions": ["status"], "sort": [{"field": "aov", "dir": "desc"}], "limit": 3},
         "Aov by year and status, all time, top 3 by aov"),
    ],
)
def test_interpretation(service, spec, text):
    assert service.run(spec)["interpretation"] == text


def test_empty_result_warning(service):
    result = service.run({"metrics": ["revenue"], "time": {"grain": "month", "range": {"start": "2026-07-01", "end": "2026-08-01"}}})
    assert result["rows"] == []
    assert [w["code"] for w in result["warnings"]] == ["empty_result"]
    assert "2026-07-01 to 2026-07-31" in result["warnings"][0]["message"]


def test_null_metric_warning(service):
    result = service.run({"metrics": ["revenue"], "dimensions": ["status"]})
    assert "null_metric" in [w["code"] for w in result["warnings"]]


def test_truncated_by_limit_reports_the_total(service):
    # Contract example post_query/ok_truncated: more rows exist than shown → truncated, with the total.
    result = service.run({"metrics": ["revenue"], "time": {"grain": "day"}, "limit": 3})
    assert result["truncated"] is True and result["row_count"] == 3
    [w] = [w for w in result["warnings"] if w["code"] == "truncated"]
    assert w["message"] == "Showing the first 3 of 21 rows."


def test_limit_equal_to_total_is_not_truncated(service):
    result = service.run({"metrics": ["revenue"], "dimensions": ["status"], "limit": 3})
    assert result["row_count"] == 3 and result["truncated"] is False


def test_truncated_by_row_cap(service):
    small = QueryService(service.source, now=lambda: NOW, max_rows=3)
    result = small.run({"metrics": ["revenue"], "time": {"grain": "day"}})
    assert result["truncated"] is True and result["row_count"] == 3
    [w] = [w for w in result["warnings"] if w["code"] == "truncated"]
    assert w["message"] == "Showing the first 3 of 21 rows."


def test_reconciliation_catches_a_lying_join(tmp_path, fixture_db_path):
    # Declare orders -> order_items as many-to-one although an order has many
    # items: revenue by product category now double counts order 5.
    text = (FIXTURES / "model.yaml").read_text().replace(
        '      customers:      { on: "orders.customer_id = customers.id",               type: many_to_one }\n',
        '      customers:      { on: "orders.customer_id = customers.id",               type: many_to_one }\n'
        '      order_items:    { on: "orders.id = order_items.order_id",                type: many_to_one }\n',
    )
    (tmp_path / "m.yaml").write_text(text)
    service = QueryService(DataSource(fixture_db_path, load_model(tmp_path / "m.yaml")), now=lambda: NOW)
    result = service.run({"metrics": ["revenue"], "dimensions": ["product_category"]})
    assert "reconciliation_mismatch" in [w["code"] for w in result["warnings"]]


def test_no_reconciliation_for_non_additive_or_limited(service):
    for spec in ({"metrics": ["aov"], "dimensions": ["region"]},
                 {"metrics": ["revenue"], "dimensions": ["region"], "limit": 2}):
        assert "reconciliation_mismatch" not in [w["code"] for w in service.run(spec)["warnings"]]


# --- failures ------------------------------------------------------------


def test_validation_failure(service, log):
    with pytest.raises(QueryFailed) as e:
        service.run({"metrics": ["revnue"], "dimensions": ["country"]})
    failure = e.value
    assert failure.http_status == 400
    validate_against("error", failure.to_dict())
    assert failure.to_dict()["status"] == "rejected"
    assert [x["code"] for x in failure.to_dict()["errors"]] == ["unknown_metric", "unknown_dimension"]
    assert log.entries[-1]["status"] == "rejected"
    assert log.entries[-1]["error_code"] == "unknown_metric"


def test_compile_error(service, monkeypatch, log):
    def boom(*_):
        raise RuntimeError("compiler bug")

    monkeypatch.setattr("llm_bi.query_service.compile_query", boom)
    with pytest.raises(QueryFailed) as e:
        service.run({"metrics": ["revenue"]})
    assert e.value.http_status == 500
    assert e.value.to_dict()["errors"][0]["code"] == "compile_error"
    assert e.value.to_dict()["status"] == "error"
    assert log.entries[-1]["error_stage"] == "compile"


def test_guard_failure_is_an_internal_error(service, monkeypatch):
    from llm_bi.sql.compiler import CompiledQuery

    monkeypatch.setattr("llm_bi.query_service.compile_query", lambda *_: CompiledQuery("DELETE FROM orders", {}, []))
    with pytest.raises(QueryFailed) as e:
        service.run({"metrics": ["revenue"]})
    assert e.value.http_status == 500
    assert e.value.to_dict()["errors"][0]["stage"] == "guard"


def test_timeout(service, monkeypatch):
    def slow(*_, **__):
        raise QueryTimeout(10)

    monkeypatch.setattr("llm_bi.query_service.execute", slow)
    with pytest.raises(QueryFailed) as e:
        service.run({"metrics": ["revenue"], "time": {"grain": "day"}})
    assert e.value.http_status == 504
    err = e.value.to_dict()["errors"][0]
    assert err["code"] == "query_timeout" and err["suggestions"] == ["week", "month"]


def test_log_records_success(service, log):
    service.run({"metrics": ["revenue"]})
    entry = log.entries[-1]
    assert entry["status"] == "ok"
    assert entry["row_count"] == 1
    assert "SUM(CASE WHEN" in entry["sql_text"]
    assert entry["query_spec"]["metrics"] == ["revenue"]
    assert entry["duration_ms"] >= 0


def test_refreshes_model_before_each_query(service, monkeypatch):
    calls = []
    monkeypatch.setattr(service.source, "refresh_if_changed", lambda: calls.append(1) or False)
    service.run({"metrics": ["revenue"]})
    assert calls == [1]
