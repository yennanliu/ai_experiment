"""The fixture DB must contain every awkward case from tech design §13.

Each test names one case; the hand-computed expectations in later stages
rely on these rows being exactly as described here.
"""


def one(db, sql, *params):
    return db.execute(sql, params).fetchone()


def test_tables_and_row_counts(fixture_db):
    counts = {
        t: one(fixture_db, f"SELECT COUNT(*) FROM {t}")[0]
        for t in ["customers", "orders", "products", "order_items", "product_tags"]
    }
    assert counts == {"customers": 6, "orders": 21, "products": 3, "order_items": 7, "product_tags": 4}


def test_order_without_customer(fixture_db):
    assert one(fixture_db, "SELECT COUNT(*) FROM orders WHERE customer_id IS NULL")[0] == 2


def test_customer_without_region(fixture_db):
    assert one(fixture_db, "SELECT COUNT(*) FROM customers WHERE region IS NULL")[0] == 1


def test_cancelled_and_refunded_orders(fixture_db):
    rows = dict(fixture_db.execute("SELECT status, COUNT(*) FROM orders GROUP BY status").fetchall())
    assert rows == {"paid": 17, "cancelled": 2, "refunded": 2}


def test_null_amount(fixture_db):
    assert one(fixture_db, "SELECT COUNT(*) FROM orders WHERE amount IS NULL AND status = 'paid'")[0] == 1


def test_month_with_no_orders(fixture_db):
    assert one(fixture_db, "SELECT COUNT(*) FROM orders WHERE created_at LIKE '2026-07-%'")[0] == 0


def test_boundary_timestamps(fixture_db):
    stamps = {r[0] for r in fixture_db.execute("SELECT created_at FROM orders")}
    assert "2025-12-31 23:59:59" in stamps  # year end
    assert "2026-01-01 00:00:00" in stamps  # year start
    assert "2026-03-31 23:59:59" in stamps  # month end
    assert "2026-04-01 00:00:00" in stamps  # month start
    assert "2024-02-29 12:00:00" in stamps  # leap day
    assert "2026-12-01 09:00:00" in stamps  # current (partial) month


def test_price_band_boundaries(fixture_db):
    amounts = {r[0] for r in fixture_db.execute("SELECT amount FROM orders")}
    assert {500.0, 2000.0, 1999.99} <= amounts


def test_many_to_many_tags(fixture_db):
    # product 1 has two tags, so joining orders → items → tags would duplicate rows.
    assert one(fixture_db, "SELECT COUNT(*) FROM product_tags WHERE product_id = 1")[0] == 2


def test_order_with_several_items(fixture_db):
    assert one(fixture_db, "SELECT COUNT(*) FROM order_items WHERE order_id = 5")[0] == 2


def test_region_values_differ_only_in_case(fixture_db):
    regions = {r[0] for r in fixture_db.execute("SELECT region FROM customers WHERE region IS NOT NULL")}
    assert {"North", "north"} <= regions


def test_fixture_schema_matches_sample_schema(fixture_db, tmp_path):
    from scripts.seed_sample_db import SCHEMA_SQL
    import sqlite3

    sample = sqlite3.connect(tmp_path / "s.db")
    sample.executescript(SCHEMA_SQL)

    def shape(conn):
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: [(c[1], c[2]) for c in conn.execute(f"PRAGMA table_info({t})")] for t in tables}

    assert shape(fixture_db) == shape(sample)
