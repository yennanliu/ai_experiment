"""B8: /api/query on the sample DB answers fast enough (p95 < 500 ms, no LLM)."""

import statistics
import time
from pathlib import Path

from fastapi.testclient import TestClient

from llm_bi.main import create_app
from llm_bi.settings import Settings
from tests.api.harness import Ticking

SPECS = [
    {"metrics": ["revenue"]},
    {"metrics": ["revenue", "order_count"], "dimensions": ["region"], "time": {"grain": "month", "range": "last_12_months"}},
    {"metrics": ["aov"], "dimensions": ["status"], "time": {"grain": "week", "range": "last_12_weeks"}},
    {"metrics": ["items_sold"], "dimensions": ["product_category", "region"]},
    {"metrics": ["revenue"], "dimensions": ["cohort_month"]},
    {"metrics": ["revenue"], "time": {"grain": "day", "range": "last_90_days"},
     "transforms": [{"type": "period_over_period", "metric": "revenue"}]},
    {"metrics": ["revenue"], "dimensions": ["region"], "time": {"grain": "month"},
     "transforms": [{"type": "pct_of_total", "metric": "revenue"}]},
]


def test_query_p95_under_500ms(sample_db_path, tmp_path):
    settings = Settings(data_db_path=sample_db_path, app_db_path=tmp_path / "app.db",
                        semantic_dir=Path(__file__).resolve().parents[2] / "semantic", static_dir=tmp_path / "none")
    client = TestClient(create_app(settings, now=Ticking()))
    client.post("/api/query", json={"spec": SPECS[0]})       # warm-up: open DB, check model
    timings = []
    for _ in range(5):
        for spec in SPECS:
            t0 = time.perf_counter()
            resp = client.post("/api/query", json={"spec": spec})
            timings.append(time.perf_counter() - t0)
            assert resp.status_code == 200, resp.text
    p95 = statistics.quantiles(timings, n=20)[18]
    assert p95 < 0.5, f"p95 {p95 * 1000:.0f} ms"
