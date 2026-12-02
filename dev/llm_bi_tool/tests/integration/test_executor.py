"""B4: executor and data source (tech design §6, §12)."""

import os
import shutil
import sqlite3
import time
from pathlib import Path

import pytest

from llm_bi.semantic import load_model
from llm_bi.sql.executor import DataSource, ExecutionError, QueryTimeout, execute, open_readonly
from llm_bi.sql.guard import GuardError

MODEL = Path(__file__).resolve().parents[1] / "fixtures" / "model.yaml"
TABLES = {"orders", "customers", "order_items", "products", "product_tags"}
SLOW = "SELECT COUNT(*) AS n FROM orders a, orders b, orders c, orders d, orders e, orders f LIMIT 1"


@pytest.fixture
def conn(fixture_db_path):
    c = open_readonly(fixture_db_path)
    yield c
    c.close()


def test_runs_a_query(conn):
    result = execute(conn, "SELECT orders.status AS status, COUNT(orders.id) AS n FROM orders GROUP BY 1 ORDER BY 1 LIMIT 10", {}, TABLES)
    assert result.columns == ["status", "n"]
    assert result.rows == [["cancelled", 2], ["paid", 17], ["refunded", 2]]
    assert result.truncated is False
    assert result.duration_ms >= 0


def test_binds_params(conn):
    result = execute(conn, "SELECT COUNT(orders.id) AS n FROM orders WHERE orders.status = :p0 LIMIT 1", {"p0": "paid"}, TABLES)
    assert result.rows == [[17]]


def test_truncates_at_max_rows(conn):
    result = execute(conn, "SELECT orders.id AS id FROM orders ORDER BY 1 LIMIT 100", {}, TABLES, max_rows=5)
    assert len(result.rows) == 5
    assert result.truncated is True


def test_guard_runs_first(conn):
    with pytest.raises(GuardError):
        execute(conn, "DELETE FROM orders", {}, TABLES)


def test_explain_failure_is_a_guard_error(conn):
    with pytest.raises(GuardError) as e:
        execute(conn, "SELECT orders.nope AS x FROM orders LIMIT 1", {}, TABLES)
    assert e.value.code == "guard_explain_failed"


def test_timeout_cancels_slow_query(conn):
    started = time.monotonic()
    with pytest.raises(QueryTimeout) as e:
        execute(conn, SLOW, {}, TABLES, timeout_s=0.2)
    assert time.monotonic() - started < 3
    assert e.value.code == "query_timeout"
    # the connection is still usable afterwards
    assert execute(conn, "SELECT COUNT(orders.id) AS n FROM orders LIMIT 1", {}, TABLES).rows == [[21]]


def test_read_only_connection_cannot_write_even_without_guard(fixture_db_path):
    c = open_readonly(fixture_db_path)
    with pytest.raises(sqlite3.OperationalError, match="readonly|read-only"):
        c.execute("DELETE FROM orders")
    with pytest.raises(sqlite3.OperationalError):
        c.executescript("DELETE FROM orders;")


def test_query_only_pragma_is_on(fixture_db_path):
    assert open_readonly(fixture_db_path).execute("PRAGMA query_only").fetchone()[0] == 1


def test_sqlite_error_becomes_execution_error(conn):
    with pytest.raises(ExecutionError) as e:
        # passes the guard and EXPLAIN, fails while running (integer overflow)
        execute(conn, "SELECT ABS(-9223372036854775807 - 1 + orders.id - orders.id) AS x FROM orders LIMIT 1", {}, TABLES)
    assert e.value.code == "execution_error"


def test_authorizer_is_removed_after_execute(conn):
    execute(conn, "SELECT COUNT(orders.id) AS n FROM orders LIMIT 1", {}, TABLES)
    conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()  # would be denied if left on


# --- data source ---------------------------------------------------------


@pytest.fixture
def db_copy(fixture_db_path, tmp_path):
    path = tmp_path / "data.db"
    shutil.copy(fixture_db_path, path)
    return path


def test_data_source_checks_model_on_open(db_copy):
    source = DataSource(db_copy, load_model(MODEL))
    assert source.model.unavailable == {}
    assert source.model.dimensions["region"].values


def test_data_source_reintrospects_when_file_changes(db_copy):
    source = DataSource(db_copy, load_model(MODEL))
    first = source.model
    rw = sqlite3.connect(db_copy)
    rw.execute("ALTER TABLE orders RENAME COLUMN amount TO total")
    rw.commit()
    rw.close()
    stat = db_copy.stat()
    os.utime(db_copy, (stat.st_atime, stat.st_mtime + 5))
    assert source.refresh_if_changed() is True
    assert source.model is not first
    assert not source.model.is_available("metric", "revenue")
    assert source.refresh_if_changed() is False


def test_data_source_strict_mode(db_copy):
    rw = sqlite3.connect(db_copy)
    rw.execute("ALTER TABLE orders RENAME COLUMN amount TO total")
    rw.commit()
    rw.close()
    from llm_bi.semantic import SchemaMismatchError

    with pytest.raises(SchemaMismatchError):
        DataSource(db_copy, load_model(MODEL), strict=True)


def test_data_source_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        DataSource(tmp_path / "nope.db", load_model(MODEL))


def test_allowed_tables_are_the_models_physical_tables(db_copy):
    source = DataSource(db_copy, load_model(MODEL))
    assert source.allowed_tables == TABLES
