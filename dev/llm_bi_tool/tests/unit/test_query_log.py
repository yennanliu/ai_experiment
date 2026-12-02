"""B5: the persistent query log: one row per query (tech design §6)."""

import json

from llm_bi.store.db import connect
from llm_bi.store.migrate import migrate
from llm_bi.store.query_log import QueryLog
from tests.store_helpers import Clock


def test_one_row_per_entry(tmp_path):
    conn = connect(tmp_path / "app.db")
    migrate(conn)
    log = QueryLog(conn, now=Clock())
    log.add({"status": "ok", "row_count": 3, "sql_text": "SELECT 1", "query_spec": {"metrics": ["revenue"]},
             "duration_ms": 12, "error_code": None, "error_stage": None})
    log.add({"status": "rejected", "row_count": None, "sql_text": None, "query_spec": {"metrics": ["x"]},
             "duration_ms": 1, "error_code": "unknown_metric", "error_stage": "validate",
             "user_text": "show x", "intent": "ask_metric", "error": "There is no metric called 'x'."})
    rows = log.recent(10)
    assert [r["status"] for r in rows] == ["rejected", "ok"]
    assert rows[0]["error_code"] == "unknown_metric" and rows[0]["error_stage"] == "validate"
    assert rows[0]["user_text"] == "show x" and rows[0]["intent"] == "ask_metric"
    assert json.loads(rows[1]["query_spec"]) == {"metrics": ["revenue"]}
    assert rows[1]["ts"] < rows[0]["ts"]
    assert conn.execute("SELECT COUNT(*) FROM query_log").fetchone()[0] == 2


def test_query_service_writes_to_the_persistent_log(tmp_path, fixture_db_path):
    import datetime as dt
    from pathlib import Path

    from llm_bi.query_service import QueryService
    from llm_bi.semantic import load_model
    from llm_bi.sql.executor import DataSource

    conn = connect(tmp_path / "app.db")
    migrate(conn)
    log = QueryLog(conn, now=Clock())
    model = load_model(Path(__file__).resolve().parents[1] / "fixtures" / "model.yaml")
    now = dt.datetime(2026, 12, 2, 10, tzinfo=dt.timezone(dt.timedelta(hours=8)))
    QueryService(DataSource(fixture_db_path, model), now=lambda: now, log=log).run({"metrics": ["revenue"]})
    [row] = log.recent(1)
    assert row["status"] == "ok" and row["row_count"] == 1 and "SUM(" in row["sql_text"]
