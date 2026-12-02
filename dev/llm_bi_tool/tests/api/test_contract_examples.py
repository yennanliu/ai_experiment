"""B6: every non-chat contract example, reproduced against the real app.

For each example: put the app in the state the example implies, send its
request, and check (1) the HTTP status, (2) the body validates against the
endpoint's schema, (3) the fields the frontend depends on match. The example
numbers are illustrative (no single DB yields all of them); exact numbers are
covered by tests/integration (hand-computed expectations).
"""

import csv
import io
import json
from pathlib import Path

import pytest

from llm_bi.sql.executor import QueryTimeout
from tests.api.harness import make_client, setup_state
from tests.contract_helpers import validate_against

CONTRACT = Path(__file__).resolve().parents[2] / "contract"
ENDPOINTS = {e["id"]: e for e in json.loads((CONTRACT / "endpoints.json").read_text())["endpoints"]}
EXAMPLES = sorted(p for p in (CONTRACT / "examples").glob("*/*.json") if p.parent.name != "post_chat")

STATE = {
    "post_reports/ok": "empty",
    "post_reports/err_invalid_chart_spec": "empty",
    "put_report/ok": "at_v2",
    "post_report_version_restore/err_version_conflict": "at_v4",
    "get_report/ok_model_changed": "old_model",
    "get_report_data/ok_one_chart_failing": "failing_chart",
    "post_report_undelete/err_name_taken": "churn_taken",
}
# Examples whose warnings / truncation the fixture data reproduces exactly.
DATA_EXACT = {"post_query/ok_empty", "post_query/ok_truncated"}


def key(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


def errors_of(body):
    return [(e["stage"], e["code"], e["path"]) for e in body["errors"]]


def report_fields(r):
    return (r["id"], r["name"], r["version"], r["current_version"], r["doc"], r["model_changed"], r["deleted_at"] is None)


def result_fields(r):
    return ([c for c in r["columns"]], r["spec"], r["resolved_time"], sorted(r["params"]))


def compare(endpoint: str, name: str, expected, actual) -> None:
    schema = ENDPOINTS[endpoint].get("response_schema")
    if schema == "report":
        assert report_fields(actual) == report_fields(expected)
    elif schema == "reports_list":
        f = lambda b: [(r["id"], r["name"], r["current_version"], r["deleted_at"] is None) for r in b["reports"]]
        assert f(actual) == f(expected)
    elif schema == "versions_list":
        f = lambda b: (b["report_id"], b["current_version"],
                       [(v["version"], v["parent_version"], v["source"], v["prompt"], v["model_changed"]) for v in b["versions"]])
        assert f(actual) == f(expected)
    elif schema == "diff":
        f = lambda b: (b["report_id"], b["from"], b["to"], sorted((c["kind"], c["chart_id"], c["text"]) for c in b["changes"]))
        assert f(actual) == f(expected)
    elif schema == "delete_response":
        assert actual["id"] == expected["id"]
    elif schema == "query_result":
        assert result_fields(actual) == result_fields(expected)
        if f"{endpoint}/{name}" in DATA_EXACT:
            assert (actual["truncated"], actual["row_count"]) == (expected["truncated"], expected["row_count"])
            assert {w["code"] for w in expected["warnings"]} <= {w["code"] for w in actual["warnings"]}
    elif schema == "report_data":
        # Per chart: result or error, error codes, and the (name, role) of non-transform columns.
        # The KPI chart's period-over-period column (viz compare) arrives with transforms in B8.
        def f(b):
            return (b["report_id"], b["version"], [
                (c["chart_id"],
                 [(col["name"], col["role"]) for col in c["result"]["columns"] if col["role"] != "transform"]
                 if "result" in c else errors_of(c["error"]))
                for c in b["charts"]
            ])
        assert f(actual) == f(expected)
    elif schema == "metric_catalog":
        mine = {m["name"]: (m["type"], m["table"], m["format"], m["available"]) for m in actual["metrics"]}
        for m in expected["metrics"]:
            assert mine[m["name"]] == (m["type"], m["table"], m["format"], m["available"]), m["name"]
        dims = {d["name"]: (d["type"], d["available"]) for d in actual["dimensions"]}
        for d in expected["dimensions"]:
            assert dims[d["name"]] == (d["type"], d["available"]), d["name"]
    elif schema == "schema_info":
        mine = {t["name"]: {(c["name"], c["type"]) for c in t["columns"]} for t in actual["tables"]}
        for t in expected["tables"]:
            assert {(c["name"], c["type"]) for c in t["columns"]} <= mine[t["name"]], t["name"]
    elif schema == "health":
        assert actual["status"] == expected["status"]
    else:  # pragma: no cover
        raise AssertionError(f"no comparison for {schema}")


@pytest.mark.parametrize("path", EXAMPLES, ids=key)
def test_example(path, tmp_path, fixture_db_path, monkeypatch):
    example = json.loads(path.read_text())
    endpoint, name = path.parent.name, path.stem
    client = make_client(tmp_path, fixture_db_path)
    setup_state(client, STATE.get(f"{endpoint}/{name}", "history"))
    if f"{endpoint}/{name}" == "post_query/err_query_timeout":
        def slow(*_, **__):
            raise QueryTimeout(10)
        monkeypatch.setattr("llm_bi.query_service.execute", slow)

    req = example["request"]
    resp = client.request(req["method"], req["path"], params=req.get("query"), json=req.get("body"))

    assert resp.status_code == example["status"], resp.text
    if resp.status_code >= 400:
        body = resp.json()
        validate_against("error", body)
        assert body["status"] == example["response"]["status"]
        assert errors_of(body) == errors_of(example["response"])
    elif ENDPOINTS[endpoint].get("response_schema") is None:
        assert resp.headers["content-type"].startswith("text/csv")
        header = next(csv.reader(io.StringIO(resp.text)))
        assert header == next(csv.reader(io.StringIO(example["response"])))
    else:
        body = resp.json()
        validate_against(ENDPOINTS[endpoint]["response_schema"], body)
        compare(endpoint, name, example["response"], body)


def test_every_non_chat_endpoint_has_an_example():
    covered = {p.parent.name for p in EXAMPLES}
    assert covered == set(ENDPOINTS) - {"post_chat"}
