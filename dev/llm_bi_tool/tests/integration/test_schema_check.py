"""B1: checking the semantic model against the data source (FR-3.2, tech design §8)."""

from pathlib import Path

import pytest

from llm_bi.semantic import SchemaMismatchError, check_schema, load_model

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tests" / "fixtures" / "model.yaml"


def variant(tmp_path, old, new, count=1):
    text = MODEL.read_text()
    assert text.count(old) >= count, old
    path = tmp_path / "m.yaml"
    path.write_text(text.replace(old, new, count))
    return load_model(path)


def test_fixture_model_is_fully_available(fixture_db):
    model = check_schema(load_model(MODEL), fixture_db)
    assert model.unavailable == {}
    assert all(model.is_available("metric", m) for m in model.metrics)
    assert all(model.is_available("dimension", d) for d in model.dimensions)


def test_infers_dimension_types(fixture_db):
    model = check_schema(load_model(MODEL), fixture_db)
    assert model.dimensions["region"].type == "string"
    assert model.dimensions["order_amount"].type == "number"
    assert model.dimensions["price_band"].type == "string"  # expression: default string


def test_declared_type_is_kept(tmp_path, fixture_db):
    model = variant(tmp_path, '    sql: "orders.amount"\n', '    sql: "orders.amount"\n    type: string\n')
    assert check_schema(model, fixture_db).dimensions["order_amount"].type == "string"


def test_loads_sample_values(fixture_db):
    model = check_schema(load_model(MODEL), fixture_db)
    assert model.dimensions["region"].values == ["East", "North", "South", "north"]
    assert model.dimensions["status"].values == ["cancelled", "paid", "refunded"]
    assert model.dimensions["product_category"].values == ["tools", "toys"]
    assert model.dimensions["price_band"].values is None  # not flagged sample_values


def test_too_many_distinct_values_means_unknown_set(fixture_db):
    model = check_schema(load_model(MODEL), fixture_db, max_sample_values=3)
    assert model.dimensions["region"].values is None
    assert model.dimensions["status"].values == ["cancelled", "paid", "refunded"]


def test_records_derived_table_columns(fixture_db):
    model = check_schema(load_model(MODEL), fixture_db)
    assert model.columns["customer_stats"] == ["customer_id", "first_order_at", "paid_orders", "lifetime_value"]
    assert "amount" in model.columns["orders"]


def test_missing_column_disables_dependants_only(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, '"SUM(orders.amount)"', '"SUM(orders.discount)"'), fixture_db)
    assert not model.is_available("metric", "revenue")
    assert "orders.discount" in model.unavailable_reason("metric", "revenue")
    assert not model.is_available("metric", "aov")  # ratio depends on revenue
    assert "revenue" in model.unavailable_reason("metric", "aov")
    assert model.is_available("metric", "order_count")
    assert model.is_available("dimension", "region")


def test_missing_column_in_filter(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, "orders.status = 'paid'", "orders.state = 'paid'"), fixture_db)
    assert "orders.state" in model.unavailable_reason("metric", "revenue")


def test_missing_table(tmp_path, fixture_db):
    text = MODEL.read_text()
    text = text.replace("tables:\n", "tables:\n  refunds:\n    primary_key: id\n", 1)
    text = text.replace("metrics:\n", 'metrics:\n  refund_total:\n    table: refunds\n    sql: "SUM(refunds.amount)"\n', 1)
    (tmp_path / "m.yaml").write_text(text)
    model = check_schema(load_model(tmp_path / "m.yaml"), fixture_db)
    assert not model.is_available("table", "refunds")
    assert "refunds" in model.unavailable_reason("metric", "refund_total")
    assert model.is_available("metric", "revenue")


def test_broken_join_disables_items_that_need_it(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, "orders.customer_id = customers.id", "orders.client_id = customers.id"), fixture_db)
    assert not model.is_available("join", "orders->customers")
    assert model.is_available("dimension", "region")  # still usable from tables that can reach customers


def test_broken_derived_table_sql(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, "      FROM orders\n", "      FROM no_such_table\n"), fixture_db)
    assert not model.is_available("table", "customer_stats")
    assert not model.is_available("dimension", "cohort_month")
    assert not model.is_available("metric", "avg_orders_per_customer")
    assert model.is_available("metric", "revenue")


def test_derived_table_missing_declared_column(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, "lifetime_value]", "lifetime_value, churn_flag]"), fixture_db)
    assert "churn_flag" in model.unavailable_reason("table", "customer_stats")


def test_time_column_missing(tmp_path, fixture_db):
    model = check_schema(variant(tmp_path, "    time_column: created_at\n", "    time_column: placed_at\n"), fixture_db)
    assert "orders.placed_at" in model.unavailable_reason("time_column", "orders")
    assert model.is_available("metric", "revenue")  # still usable without time


def test_strict_mode_raises_with_every_reason(tmp_path, fixture_db):
    model = variant(tmp_path, '"SUM(orders.amount)"', '"SUM(orders.discount)"')
    with pytest.raises(SchemaMismatchError) as e:
        check_schema(model, fixture_db, strict=True)
    assert "orders.discount" in str(e.value)


def test_check_does_not_modify_the_loaded_model(fixture_db):
    loaded = load_model(MODEL)
    check_schema(loaded, fixture_db)
    assert loaded.dimensions["region"].type is None


def test_sample_model_loads_against_sample_db(tmp_path):
    import sqlite3

    from scripts.seed_sample_db import seed

    db = sqlite3.connect(seed(tmp_path / "sample.db"))
    model = check_schema(load_model(ROOT / "semantic"), db)
    assert model.unavailable == {}
    assert any(t.derived for t in model.tables.values())
    assert any(m.kind == "ratio" for m in model.metrics.values())
    assert any(m.aliases for m in model.metrics.values())


def test_infers_date_type_from_declared_column_type(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "d.db")
    db.executescript("CREATE TABLE events (id INTEGER PRIMARY KEY, happened_on DATE, kind TEXT);")
    (tmp_path / "m.yaml").write_text(
        "tables:\n  events:\n    primary_key: id\n"
        "dimensions:\n  happened_on: { sql: events.happened_on, table: events }\n  kind: { sql: events.kind, table: events }\n"
        "metrics:\n  event_count: { table: events, sql: COUNT(events.id) }\n"
    )
    model = check_schema(load_model(tmp_path / "m.yaml"), db)
    assert model.dimensions["happened_on"].type == "date"
    assert model.dimensions["kind"].type == "string"


def test_item_needing_an_unreachable_table_is_unavailable(tmp_path, fixture_db):
    # a dimension on customers that also reads orders: customers → orders is one-to-many
    model = variant(tmp_path, 'sql: "customers.region"', 'sql: "customers.region || orders.status"')
    model = check_schema(model, fixture_db)
    assert "one-to-many" in model.unavailable_reason("dimension", "region")


def test_multi_table_dimension_is_not_sampled(tmp_path, fixture_db):
    model = variant(tmp_path, 'sql: "orders.status"', 'sql: "orders.status || customers.region"')
    assert check_schema(model, fixture_db).dimensions["status"].values is None
