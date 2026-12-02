"""B4: SQL guard (tech design §12).

Two independent layers must each block every deny-list statement on their
own: the parse check (sqlglot) and SQLite's authorizer callback.
"""

import shutil
import sqlite3
from pathlib import Path

import pytest

from llm_bi.sql.guard import GuardError, authorizer, check_sql

CORPUS = Path(__file__).parent / "guard_corpus"
SNAPSHOTS = Path(__file__).parent / "snapshots"
DENY = sorted(CORPUS.glob("*.sql"))
ALLOW = sorted(SNAPSHOTS.glob("*.sql"))
TABLES = {"orders", "customers", "order_items", "products", "product_tags"}

EXPECTED_CODE = {
    "insert": "guard_not_select",
    "update": "guard_not_select",
    "delete": "guard_not_select",
    "drop": "guard_not_select",
    "create": "guard_not_select",
    "attach": "guard_forbidden",
    "pragma": "guard_forbidden",
    "replace": "guard_not_select",
    "cte_insert": "guard_not_select",
    "two_statements": "guard_multiple_statements",
    "hidden_after_comment": "guard_multiple_statements",
    "load_extension": "guard_forbidden_function",
    "forbidden_function": "guard_forbidden_function",
    "table_outside_model": "guard_unknown_table",
}


def test_corpus_is_complete():
    assert {p.stem for p in DENY} == set(EXPECTED_CODE)


@pytest.mark.parametrize("path", ALLOW, ids=lambda p: p.stem)
def test_compiled_sql_passes_parse_check(path):
    check_sql(path.read_text(), TABLES)


@pytest.mark.parametrize("path", DENY, ids=lambda p: p.stem)
def test_parse_check_alone_blocks(path):
    with pytest.raises(GuardError) as e:
        check_sql(path.read_text(), TABLES)
    assert e.value.code == EXPECTED_CODE[path.stem]
    assert e.value.message


@pytest.fixture
def writable_copy(fixture_db_path, tmp_path):
    """A writable DB so that only the authorizer (not read-only mode) can stop writes."""
    path = tmp_path / "rw.db"
    shutil.copy(fixture_db_path, path)
    conn = sqlite3.connect(path)
    conn.set_authorizer(authorizer(TABLES))
    yield conn, path
    conn.close()


@pytest.mark.parametrize("path", DENY, ids=lambda p: p.stem)
def test_authorizer_alone_blocks(writable_copy, path):
    conn, db_path = writable_copy
    before = (db_path.read_bytes(),)
    with pytest.raises((sqlite3.DatabaseError, sqlite3.ProgrammingError, sqlite3.Warning)):
        conn.execute(path.read_text()).fetchall()
    conn.commit()
    assert (db_path.read_bytes(),) == before


@pytest.mark.parametrize("path", ALLOW, ids=lambda p: p.stem)
def test_authorizer_allows_compiled_sql(writable_copy, path):
    conn, _ = writable_copy
    params = {"start": "2026-01-01", "end": "2026-12-01", "previous_start": "2025-12-01", "previous_end": "2026-01-01",
              "p0": "x", "p1": "y"}
    sql = path.read_text()
    conn.execute(sql, {k: v for k, v in params.items() if f":{k}" in sql}).fetchall()


def test_missing_limit_is_rejected():
    with pytest.raises(GuardError) as e:
        check_sql("SELECT COUNT(orders.id) AS n FROM orders", TABLES)
    assert e.value.code == "guard_missing_limit"


def test_unparsable_sql_is_rejected():
    with pytest.raises(GuardError) as e:
        check_sql("SELEC nonsense FROM", TABLES)
    assert e.value.code == "guard_not_select"


def test_cte_names_count_as_known_tables():
    check_sql("WITH s AS (SELECT orders.id FROM orders) SELECT COUNT(s.id) AS n FROM s LIMIT 1", TABLES)


def test_union_is_allowed_with_limit():
    check_sql("SELECT orders.id FROM orders UNION ALL SELECT customers.id FROM customers LIMIT 5", TABLES)


def test_comment_inside_a_single_statement_is_fine():
    check_sql("SELECT COUNT(orders.id) AS n /* ; DROP TABLE x */ FROM orders LIMIT 1", TABLES)
