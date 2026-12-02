"""Build a real app (fixture data, temp app.db) and put it in the state an example implies."""

from __future__ import annotations

import datetime as dt
import shutil
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from llm_bi.api.services import get_services
from llm_bi.main import create_app
from llm_bi.settings import Settings
from llm_bi.store.reports import ReportStore
from tests.store_helpers import AOV, REVENUE, chart, doc

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TZ = dt.timezone(dt.timedelta(hours=8))
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=TZ)
OLD_HASH = "0" * 64

# discount_total reads a column the data source lacks → unavailable (as in the get_metrics example).
EXTRA_MODEL = """\
metrics:
  discount_total:
    description: "Sum of discounts"
    table: orders
    sql: "SUM(orders.discount)"
    additive: true
    format: currency
"""


class Ticking:
    """NOW, then one second later on every call: distinct, ordered timestamps on the same day."""

    def __init__(self, start=NOW):
        self.t = start - dt.timedelta(seconds=1)

    def __call__(self):
        self.t += dt.timedelta(seconds=1)
        return self.t


def build_data_db(path: Path, fixture_db_path: Path) -> Path:
    shutil.copy(fixture_db_path, path)
    conn = sqlite3.connect(path)
    conn.execute("INSERT INTO customers (id, name, region, created_at) VALUES (7, 'Wes', 'West', '2026-06-01 10:00:00')")
    conn.commit()
    conn.close()
    return path


def make_client(tmp_path: Path, fixture_db_path: Path, llm=None) -> TestClient:
    semantic = tmp_path / "semantic"
    semantic.mkdir()
    shutil.copy(FIXTURES / "model.yaml", semantic / "model.yaml")
    (semantic / "extra.yaml").write_text(EXTRA_MODEL)
    settings = Settings(
        data_db_path=build_data_db(tmp_path / "data.db", fixture_db_path),
        app_db_path=tmp_path / "app.db",
        semantic_dir=semantic,
        static_dir=tmp_path / "no_static",
    )
    return TestClient(create_app(settings, now=Ticking(), llm=llm))


def services(client: TestClient):
    return get_services(client.app)


def _old_store(store: ReportStore) -> ReportStore:
    old = ReportStore(store.conn, model_hash=OLD_HASH, now=store.now)
    old.register_model(OLD_HASH, 0, "version: 0\n")
    return old


SALES_V1 = doc(charts=[REVENUE])
SALES_V2 = doc(charts=[REVENUE, AOV])
SALES_V3 = doc(charts=[chart(REVENUE, type="line"), AOV])


def _history(store: ReportStore, *, all_old=False, failing_chart=False, upto=3) -> None:
    """Report 1 'Sales Overview' v1 (old model) → v2 (+AOV) → v3 (line, NL); 2 'My charts';
    4 'Churn (old)' at v2, deleted. Id 3 is created and removed so the ids match the examples."""
    old = _old_store(store)
    writer = old if all_old else store
    sales = old.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    store.create("My charts")
    filler = store.create("filler")
    churn = store.create("Churn (old)", charts=[REVENUE])
    writer.save(churn["id"], base_version=1, doc=doc(name="Churn (old)", charts=[], description=None), source="ui")
    store.delete(churn["id"])
    store.conn.execute("DELETE FROM report_versions WHERE report_id = ?", (filler["id"],))
    store.conn.execute("DELETE FROM reports WHERE id = ?", (filler["id"],))
    if upto >= 2:
        writer.save(sales["id"], base_version=1, doc=SALES_V2, source="ui")
    if upto >= 3:
        v3 = SALES_V3
        if failing_chart:
            v3 = doc(charts=[chart(REVENUE, type="line"), chart(AOV, metrics=["discount_total"])])
        writer.save(sales["id"], base_version=2, doc=v3, source="nl", prompt="make the revenue chart a line chart")


def setup_state(client: TestClient, state: str) -> None:
    store = services(client).store
    if state == "empty":
        return
    if state == "history":
        _history(store)
    elif state == "at_v2":
        _history(store, upto=2)
    elif state == "at_v4":
        _history(store)
        store.restore(1, version=1, base_version=3)
    elif state == "old_model":
        _history(store, all_old=True)
    elif state == "failing_chart":
        _history(store, failing_chart=True)
    elif state == "churn_taken":
        _history(store)
        store.create("Churn (old)")
    else:  # pragma: no cover - a typo in a test table
        raise ValueError(state)
