"""B6: HTTP behavior beyond the examples: status mapping, malformed requests, CSV, OpenAPI."""

import csv
import io
import json
from pathlib import Path

import pytest

from llm_bi.api.errors import STORE_STATUS
from tests.api.harness import make_client, services, setup_state
from tests.contract_helpers import validate_against
from tests.store_helpers import AOV, REVENUE, chart

CONTRACT = Path(__file__).resolve().parents[2] / "contract"
CODES = {c["code"]: c for c in json.loads((CONTRACT / "error_codes.json").read_text())["codes"]}
ENDPOINTS = json.loads((CONTRACT / "endpoints.json").read_text())["endpoints"]


@pytest.fixture
def client(tmp_path, fixture_db_path):
    c = make_client(tmp_path, fixture_db_path)
    setup_state(c, "history")
    return c


def codes(resp):
    body = resp.json()
    validate_against("error", body)
    return [e["code"] for e in body["errors"]]


def test_store_status_map_matches_contract():
    for code, status in STORE_STATUS.items():
        assert CODES[code]["http_status"] == status and CODES[code]["stage"] == "store"
    assert set(STORE_STATUS) == {c for c, v in CODES.items() if v["stage"] == "store"}


def test_openapi_lists_every_non_chat_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    for e in ENDPOINTS:
        if e["id"] == "post_chat":
            continue
        templated = e["path"]
        assert templated in paths and e["method"].lower() in paths[templated], e["id"]
    assert client.get("/docs").status_code == 200


# --- malformed requests: 422 malformed_request ----------------------------------


@pytest.mark.parametrize(
    "method, path, body",
    [
        ("POST", "/api/query", {}),
        ("POST", "/api/query", {"spec": "revenue"}),
        ("POST", "/api/query", {"spec": {"metrics": ["revenue"]}, "extra": 1}),
        ("POST", "/api/reports", {}),
        ("POST", "/api/reports", {"name": ""}),
        ("POST", "/api/reports", {"name": "X", "charts": [{"id": "bad id", "title": "t", "query_spec": {"metrics": ["revenue"]}, "viz_spec": {"type": "bar"}}]}),
        ("POST", "/api/reports", {"name": "X", "charts": [{"id": "c_abcd", "title": "t", "query_spec": {"metrics": ["revenue"]}, "viz_spec": {"type": "donut"}}]}),
        ("PUT", "/api/reports/1", {"doc": {"spec_format": 1, "name": "A", "charts": []}, "source": "ui"}),
        ("PUT", "/api/reports/1", {"base_version": 3, "doc": {"name": "A", "charts": []}, "source": "ui"}),
        ("PUT", "/api/reports/1", {"base_version": 3, "doc": {"spec_format": 1, "name": "A", "charts": []}, "source": "restore"}),
        ("POST", "/api/reports/1/versions/1/restore", {}),
        ("GET", "/api/reports/1/diff", None),
        ("GET", "/api/reports/abc", None),
    ],
)
def test_malformed_requests(client, method, path, body):
    resp = client.request(method, path, json=body)
    assert resp.status_code == 422, resp.text
    body = resp.json()
    validate_against("error", body)
    assert body["status"] == "rejected"
    assert {e["code"] for e in body["errors"]} == {"malformed_request"}
    assert {e["stage"] for e in body["errors"]} == {"request"}


def test_non_json_body_is_malformed(client):
    resp = client.post("/api/query", content=b"not json", headers={"content-type": "application/json"})
    assert resp.status_code == 422 and codes(resp) == ["malformed_request"]


def test_duplicate_chart_ids_are_rejected(client):
    resp = client.post("/api/reports", json={"name": "Dup", "charts": [REVENUE, REVENUE]})
    assert resp.status_code == 400
    body = resp.json()
    assert [(e["code"], e["path"]) for e in body["errors"]] == [("invalid_shape", "charts[1].id")]


# --- validation, not found, conflict ------------------------------------------------------


def test_update_validates_every_chart(client):
    doc = client.get("/api/reports/1").json()["doc"]
    doc["charts"].append({**chart(AOV, metrics=["profit"], dimensions=["country"]), "id": "c_0001"})
    resp = client.put("/api/reports/1", json={"base_version": 3, "doc": doc, "source": "ui"})
    assert resp.status_code == 400
    assert [(e["code"], e["path"]) for e in resp.json()["errors"]] == [
        ("unknown_metric", "doc.charts[2].query_spec.metrics[0]"),
        ("unknown_dimension", "doc.charts[2].query_spec.dimensions[0]"),
    ]
    assert client.get("/api/reports/1").json()["current_version"] == 3  # nothing saved


def test_unavailable_metric_cannot_be_saved(client):
    resp = client.post("/api/reports", json={"name": "D", "charts": [chart(REVENUE, metrics=["discount_total"], dimensions=None)]})
    assert resp.status_code == 400 and codes(resp) == ["metric_unavailable"]


def test_status_codes(client):
    assert client.get("/api/reports/99").status_code == 404
    assert codes(client.get("/api/reports/1/versions/9")) == ["version_not_found"]
    assert client.get("/api/reports/1/versions/9").status_code == 404
    assert codes(client.get("/api/reports/1/data", params={"version": 9})) == ["version_not_found"]
    r = client.put("/api/reports/1", json={"base_version": 1, "doc": client.get("/api/reports/1").json()["doc"], "source": "ui"})
    assert r.status_code == 409 and codes(r) == ["version_conflict"]
    r = client.post("/api/reports", json={"name": "My charts"})
    assert r.status_code == 409 and codes(r) == ["name_taken"]
    assert codes(client.get("/api/reports/1/charts/c_zzzz/csv")) == ["chart_not_found"]
    assert codes(client.delete("/api/reports/4")) == ["report_not_found"]  # already deleted


def test_create_then_full_lifecycle(client):
    r = client.post("/api/reports", json={"name": "Life", "charts": [REVENUE], "source": "nl", "prompt": "revenue by region"})
    assert r.status_code == 201
    rid = r.json()["id"]
    r = client.put(f"/api/reports/{rid}", json={"base_version": 1, "doc": {**r.json()["doc"], "charts": [REVENUE, AOV]}, "source": "ui"})
    assert r.json()["version"] == 2
    assert client.get(f"/api/reports/{rid}/diff", params={"from": 1, "to": 2}).json()["changes"][0]["kind"] == "chart_added"
    assert client.post(f"/api/reports/{rid}/versions/1/restore", json={"base_version": 2}).json()["version"] == 3
    versions = client.get(f"/api/reports/{rid}/versions").json()["versions"]
    assert [v["source"] for v in versions] == ["restore", "ui", "nl"]
    assert client.delete(f"/api/reports/{rid}").status_code == 200
    assert rid in [x["id"] for x in client.get("/api/reports", params={"deleted": "true"}).json()["reports"]]
    assert client.post(f"/api/reports/{rid}/undelete").json()["deleted_at"] is None


# --- report data and CSV --------------------------------------------------------------------


def test_one_failing_chart_does_not_fail_the_report(tmp_path, fixture_db_path):
    c = make_client(tmp_path, fixture_db_path)
    setup_state(c, "failing_chart")
    body = c.get("/api/reports/1/data").json()
    validate_against("report_data", body)
    ok, bad = body["charts"]
    assert "result" in ok and ok["result"]["row_count"] > 0
    assert bad["error"]["errors"][0]["code"] == "metric_unavailable"


def test_data_for_an_old_version(client):
    body = client.get("/api/reports/1/data", params={"version": 1}).json()
    assert body["version"] == 1 and [c["chart_id"] for c in body["charts"]] == ["c_7f3a"]


def test_csv_matches_json(client):
    result = client.get("/api/reports/1/data").json()["charts"][0]["result"]
    resp = client.get("/api/reports/1/charts/c_7f3a/csv")
    assert resp.status_code == 200
    assert 'filename="sales-overview-c_7f3a.csv"' in resp.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(resp.text)))
    assert rows[0] == [c["label"] for c in result["columns"]]
    assert rows[1:] == [["" if v is None else str(v) for v in row] for row in result["rows"]]


def test_csv_failure_is_a_json_error(client, monkeypatch):
    store = services(client).store
    doc = store.get(1)["doc"]
    doc["charts"][0]["query_spec"]["metrics"] = ["discount_total"]
    store.save(1, base_version=3, doc=doc, source="ui")  # bypasses API validation on purpose
    resp = client.get("/api/reports/1/charts/c_7f3a/csv")
    assert resp.status_code == 400 and codes(resp) == ["metric_unavailable"]


# --- query, metrics, schema ---------------------------------------------------------------


def test_query_writes_the_persistent_log(client):
    client.post("/api/query", json={"spec": {"metrics": ["revenue"]}})
    client.post("/api/query", json={"spec": {"metrics": ["revnue"]}})
    rows = services(client).query_log.recent(2)
    assert [(r["status"], r["error_code"]) for r in rows] == [("rejected", "unknown_metric"), ("ok", None)]


def test_metrics_catalog_reflects_the_model(client):
    body = client.get("/api/metrics").json()
    revenue = next(m for m in body["metrics"] if m["name"] == "revenue")
    assert revenue["sql"] == "SUM(orders.amount) WHERE orders.status = 'paid'" and revenue["aliases"] == ["sales"]
    discount = next(m for m in body["metrics"] if m["name"] == "discount_total")
    assert discount["available"] is False and "discount" in discount["unavailable_reason"]
    region = next(d for d in body["dimensions"] if d["name"] == "region")
    assert "West" in region["values"]
    assert body["model_hash"] == services(client).source.model.hash


def test_schema_lists_data_tables_only(client):
    names = [t["name"] for t in client.get("/api/schema").json()["tables"]]
    assert names == sorted(names) and "orders" in names and not any(n.startswith("sqlite_") for n in names)
