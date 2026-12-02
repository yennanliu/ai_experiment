"""B3: SQL compiler (tech design §3.4, §12).

Snapshot files in tests/unit/snapshots/<case>.sql hold the reviewed SQL.
Regenerate after an intended change with UPDATE_SNAPSHOTS=1 and review
the diff before committing (tech design §13: never bulk-accept).
"""

import os
from pathlib import Path

import pytest
import sqlglot

from tests.compile_helpers import compiled, run

SNAPSHOTS = Path(__file__).parent / "snapshots"

R3M = {"grain": "month", "range": "last_3_months"}
CASES = {
    "single_metric": {"metrics": ["order_count"]},
    "metric_filter_in_case_when": {"metrics": ["revenue"]},
    "two_metrics": {"metrics": ["revenue", "order_count"]},
    "ratio_nullif": {"metrics": ["aov"]},
    "count_distinct": {"metrics": ["order_count"], "dimensions": ["status"]},
    "one_join_left_unknown": {"metrics": ["revenue"], "dimensions": ["region"]},
    "multi_hop_join": {"metrics": ["items_sold"], "dimensions": ["region"]},
    "join_for_metric_filter": {"metrics": ["items_sold"]},
    "two_dimensions": {"metrics": ["items_sold"], "dimensions": ["region", "product_category"]},
    "derived_table_cte": {"metrics": ["revenue"], "dimensions": ["cohort_month"]},
    "derived_table_base": {"metrics": ["avg_orders_per_customer"]},
    "expression_dimension": {"metrics": ["order_count"], "dimensions": ["price_band"]},
    "number_dimension": {"metrics": ["order_count"], "dimensions": ["order_amount"]},
    "grain_day": {"metrics": ["revenue"], "time": {"grain": "day", "range": "last_7_days"}},
    "grain_week": {"metrics": ["revenue"], "time": {"grain": "week", "range": "last_8_weeks"}},
    "grain_month": {"metrics": ["revenue"], "dimensions": ["region"], "time": R3M},
    "grain_quarter": {"metrics": ["revenue"], "time": {"grain": "quarter", "range": "last_4_quarters"}},
    "grain_year": {"metrics": ["revenue"], "time": {"grain": "year"}},
    "range_without_grain": {"metrics": ["revenue"], "time": {"range": "last_month"}},
    "filter_eq": {"metrics": ["revenue"], "filters": [{"field": "region", "op": "=", "values": ["North"]}]},
    "filter_ne": {"metrics": ["revenue"], "filters": [{"field": "region", "op": "!=", "values": ["North"]}]},
    "filter_in": {"metrics": ["revenue"], "filters": [{"field": "region", "op": "in", "values": ["North", "South"]}]},
    "filter_not_in": {"metrics": ["revenue"], "filters": [{"field": "status", "op": "not_in", "values": ["cancelled"]}]},
    "filter_gt": {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": ">", "values": [100]}]},
    "filter_ge": {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": ">=", "values": [100]}]},
    "filter_lt": {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "<", "values": [100]}]},
    "filter_le": {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "<=", "values": [100]}]},
    "filter_between": {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "between", "values": [100, 500]}]},
    "filter_is_null": {"metrics": ["revenue"], "filters": [{"field": "region", "op": "is_null"}]},
    "filter_is_not_null": {"metrics": ["revenue"], "filters": [{"field": "region", "op": "is_not_null"}]},
    "filter_on_joined_dimension_only": {"metrics": ["items_sold"], "filters": [{"field": "product_category", "op": "=", "values": ["toys"]}]},
    "sort_and_limit": {"metrics": ["revenue"], "dimensions": ["region"], "sort": [{"field": "revenue", "dir": "desc"}], "limit": 3},
    "default_sort_metric_desc": {"metrics": ["revenue"], "dimensions": ["status"]},
    "transform_pop": {"metrics": ["revenue"], "time": R3M, "transforms": [{"type": "period_over_period", "metric": "revenue"}]},
    "transform_pop_by_dimension": {"metrics": ["revenue"], "dimensions": ["region"], "time": R3M,
                                   "transforms": [{"type": "period_over_period", "metric": "revenue"}]},
    "transform_pop_ratio_all_time": {"metrics": ["aov"], "time": {"grain": "quarter"},
                                     "transforms": [{"type": "period_over_period", "metric": "aov"}]},
    "transform_pct": {"metrics": ["revenue"], "dimensions": ["region"], "transforms": [{"type": "pct_of_total", "metric": "revenue"}]},
    "transform_pct_per_bucket": {"metrics": ["revenue", "order_count"], "dimensions": ["region"], "time": R3M,
                                 "transforms": [{"type": "pct_of_total", "metric": "order_count"}]},
    "transform_both_sorted": {"metrics": ["revenue"], "dimensions": ["region"], "time": R3M,
                              "transforms": [{"type": "period_over_period", "metric": "revenue"}, {"type": "pct_of_total", "metric": "revenue"}],
                              "sort": [{"field": "revenue_pct_of_total", "dir": "desc"}], "limit": 5},
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_snapshot(fixture_model, name):
    sql = compiled(fixture_model, CASES[name]).sql
    path = SNAPSHOTS / f"{name}.sql"
    if os.environ.get("UPDATE_SNAPSHOTS"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(sql + "\n")
    assert path.is_file(), f"no snapshot for {name}; run with UPDATE_SNAPSHOTS=1 and review"
    assert sql + "\n" == path.read_text()


def test_no_orphan_snapshots():
    assert {p.stem for p in SNAPSHOTS.glob("*.sql")} <= set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_compiled_sql_parses_as_sqlite(fixture_model, name):
    sql = compiled(fixture_model, CASES[name]).sql
    assert len(sqlglot.parse(sql, read="sqlite")) == 1


@pytest.mark.parametrize("name", sorted(CASES))
def test_compiled_sql_runs(fixture_model, fixture_db, name):
    run(fixture_db, compiled(fixture_model, CASES[name]))


def test_user_values_are_bound_never_inlined(fixture_model):
    spec = {"metrics": ["revenue"], "filters": [{"field": "price_band", "op": "in", "values": ["zz_sentinel'; DROP TABLE orders; --"]}],
            "time": {"range": {"start": "2026-01-01", "end": "2026-02-01"}}}
    q = compiled(fixture_model, spec)
    assert "zz_sentinel" not in q.sql
    assert "2026-01-01" not in q.sql
    assert "zz_sentinel'; DROP TABLE orders; --" in q.params.values()
    assert {"start": "2026-01-01", "end": "2026-02-01"}.items() <= q.params.items()


def test_metric_filter_goes_inside_the_aggregate(fixture_model):
    sql = compiled(fixture_model, {"metrics": ["revenue"]}).sql
    assert "SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END)" in sql
    assert "WHERE" not in sql


def test_count_distinct_keeps_distinct(fixture_model):
    sql = compiled(fixture_model, {"metrics": ["order_count"]}).sql
    assert "COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END)" in sql


def test_ratio_is_ratio_of_sums_with_nullif(fixture_model):
    sql = compiled(fixture_model, {"metrics": ["aov"]}).sql
    assert "NULLIF(COUNT(DISTINCT CASE WHEN" in sql
    assert "AVG(" not in sql


def test_only_needed_joins(fixture_model):
    assert "JOIN" not in compiled(fixture_model, {"metrics": ["revenue"]}).sql
    sql = compiled(fixture_model, {"metrics": ["items_sold"], "dimensions": ["region"]}).sql
    assert sql.count("LEFT JOIN") == 2
    assert sql.index("LEFT JOIN orders") < sql.index("LEFT JOIN customers")


def test_derived_tables_become_ctes(fixture_model):
    sql = compiled(fixture_model, {"metrics": ["revenue"], "dimensions": ["cohort_month"]}).sql
    assert sql.startswith("WITH customer_stats AS (")
    assert "LEFT JOIN customer_stats" in sql


def test_columns_metadata(fixture_model):
    q = compiled(fixture_model, {"metrics": ["revenue", "order_count"], "dimensions": ["region"], "time": R3M})
    cols = [(c.name, c.label, c.role, c.type, c.format) for c in q.columns]
    assert cols == [
        ("month", "Month", "time", "date", None),
        ("region", "Region", "dimension", "string", None),
        ("revenue", "Revenue", "metric", "number", "currency"),
        ("order_count", "Order count", "metric", "number", "integer"),
    ]
    assert [c.to_dict()["role"] for c in q.columns] == ["time", "dimension", "metric", "metric"]


def test_result_columns_match_metadata(fixture_model, fixture_db):
    q = compiled(fixture_model, {"metrics": ["revenue"], "dimensions": ["region"], "time": R3M})
    cursor = fixture_db.execute(q.sql, q.params)
    assert [d[0] for d in cursor.description] == [c.name for c in q.columns]


def test_compile_is_deterministic(fixture_model):
    spec = CASES["two_dimensions"]
    assert compiled(fixture_model, spec).sql == compiled(fixture_model, spec).sql


def test_count_star_with_filter_counts_matching_rows(fixture_db):
    from llm_bi.sql.compiler import _with_filters

    expr = _with_filters("COUNT(*)", ["orders.status = 'paid'"]).sql(dialect="sqlite")
    assert expr == "COUNT(CASE WHEN orders.status = 'paid' THEN 1 END)"
    assert fixture_db.execute(f"SELECT {expr} FROM orders").fetchone()[0] == 17
