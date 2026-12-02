"""B8: transforms on the fixture DB, against hand-computed values (tech design §3.5).

Paid revenue by month: 2024-02 55 | 2025-12 100 | 2026: Jan 330, Feb 1200, Mar 60,
Apr 2540, May 700, Jun 150, Jul — (no orders), Aug 90, Sep 1999.99, Oct 500, Nov 2330, Dec 410.
"""

import shutil
import sqlite3

import pytest

from llm_bi.semantic import check_schema, load_model
from tests.compile_helpers import compiled, run, same_rows
from tests.conftest import FIXTURES

POP = [{"type": "period_over_period", "metric": "revenue"}]


def rows(model, conn, spec):
    return run(conn, compiled(model, spec))


def test_previous_period_outside_the_range_is_used(fixture_model, fixture_db):
    got = rows(fixture_model, fixture_db, {"metrics": ["revenue"], "transforms": POP,
                                           "time": {"grain": "month", "range": {"start": "2026-02-01", "end": "2026-05-01"}}})
    assert same_rows(got, [["2026-02-01", 1200, 1200 / 330 - 1], ["2026-03-01", 60, 60 / 1200 - 1],
                           ["2026-04-01", 2540, 2540 / 60 - 1]], ordered=True, tol=1e-6)


def test_first_period_and_gaps_are_null(fixture_model, fixture_db):
    got = {r[0]: r[2] for r in rows(fixture_model, fixture_db, {"metrics": ["revenue"], "time": {"grain": "month"}, "transforms": POP})}
    assert got["2024-02-01"] is None                 # first period: nothing to compare with
    assert got["2025-12-01"] is None                 # previous row is 2024-02, not 2025-11
    assert got["2026-01-01"] == pytest.approx(330 / 100 - 1)
    assert got["2026-08-01"] is None                 # July has no data: no silent compare with June
    assert got["2026-09-01"] == pytest.approx(1999.99 / 90 - 1)


def test_partitioned_by_dimension(fixture_model, fixture_db):
    got = rows(fixture_model, fixture_db, {"metrics": ["order_count"], "dimensions": ["status"], "transforms":
                                           [{"type": "period_over_period", "metric": "order_count"}],
                                           "time": {"grain": "month", "range": {"start": "2026-03-01", "end": "2026-05-01"}}})
    by = {(r[0], r[1]): r[3] for r in rows_sorted(got)}
    assert by[("2026-03-01", "paid")] == pytest.approx(2 / 1 - 1)   # Mar paid: orders 6, 8; Feb paid: order 5
    assert by[("2026-04-01", "paid")] == pytest.approx(2 / 2 - 1)   # Apr paid: orders 9, 10
    assert by[("2026-03-01", "refunded")] is None                     # no refunded orders in Feb


def rows_sorted(r):
    return sorted(r, key=lambda x: (x[0], x[1]))


def test_divide_by_zero_is_null(fixture_db_path, tmp_path):
    path = tmp_path / "d.db"
    shutil.copy(fixture_db_path, path)
    conn = sqlite3.connect(path)
    conn.execute("INSERT INTO orders (id, customer_id, status, amount, created_at) VALUES (99, 1, 'cancelled', 10, '2026-02-10 10:00:00')")
    conn.commit()
    model = check_schema(load_model(FIXTURES / "model.yaml"), conn)
    got = run(conn, compiled(model, {"metrics": ["order_count"], "dimensions": ["status"],
                                     "transforms": [{"type": "period_over_period", "metric": "order_count"}],
                                     "time": {"grain": "month", "range": {"start": "2026-02-01", "end": "2026-03-01"}}}))
    cancelled = next(r for r in got if r[1] == "cancelled")
    assert cancelled[2] == 0 and cancelled[3] is None   # Jan cancelled count 0 → no ratio, not an error


def test_pct_of_total_sums_to_one(fixture_model, fixture_db):
    got = rows(fixture_model, fixture_db, {"metrics": ["revenue"], "dimensions": ["region"],
                                           "transforms": [{"type": "pct_of_total", "metric": "revenue"}]})
    assert sum(r[2] for r in got) == pytest.approx(1.0)
    share = {r[0]: r[2] for r in got}
    assert share["North"] == pytest.approx(2829.99 / 10464.99)
    assert share["(unknown)"] == pytest.approx(2100 / 10464.99)


def test_pct_of_total_is_per_time_bucket(fixture_model, fixture_db):
    got = rows(fixture_model, fixture_db, {"metrics": ["revenue"], "dimensions": ["region"],
                                           "transforms": [{"type": "pct_of_total", "metric": "revenue"}],
                                           "time": {"grain": "month", "range": {"start": "2026-09-01", "end": "2026-12-01"}}})
    for month in ("2026-09-01", "2026-10-01", "2026-11-01"):
        assert sum(r[3] for r in got if r[0] == month) == pytest.approx(1.0)
    nov = {r[1]: r[3] for r in got if r[0] == "2026-11-01"}
    assert nov == pytest.approx({"(unknown)": 2000 / 2330, "north": 330 / 2330})


def test_null_metric_gives_null_share(fixture_model, fixture_db):
    got = {r[0]: r[2] for r in rows(fixture_model, fixture_db, {"metrics": ["revenue"], "dimensions": ["status"],
                                                                 "transforms": [{"type": "pct_of_total", "metric": "revenue"}]})}
    assert got == {"paid": pytest.approx(1.0), "cancelled": None, "refunded": None}


def test_transform_columns_and_labels(fixture_model):
    q = compiled(fixture_model, {"metrics": ["aov", "revenue"], "time": {"grain": "month", "range": "last_3_months"},
                                 "transforms": [{"type": "period_over_period", "metric": "aov"},
                                                {"type": "pct_of_total", "metric": "revenue"}]})
    assert [(c.name, c.role, c.label, c.format) for c in q.columns] == [
        ("month", "time", "Month", None),
        ("aov", "metric", "AOV", "currency"),
        ("revenue", "metric", "Revenue", "currency"),
        ("aov_pop_change", "transform", "AOV vs previous month", "percent"),
        ("revenue_pct_of_total", "transform", "Revenue % of total", "percent"),
    ]


def test_sort_by_transform_column(fixture_model, fixture_db):
    got = rows(fixture_model, fixture_db, {"metrics": ["revenue"], "dimensions": ["region"], "limit": 2,
                                           "transforms": [{"type": "pct_of_total", "metric": "revenue"}],
                                           "sort": [{"field": "revenue_pct_of_total", "dir": "desc"}]})
    assert [r[0] for r in got] == ["South", "North"]
    assert got[0][2] == pytest.approx(3250 / 10464.99)   # share of ALL rows, not of the 2 shown


def test_range_starting_mid_period_keeps_its_first_bucket_partial(fixture_model, fixture_db):
    # Mar 2026 paid orders: 6 (03-03, 60) and 8 (03-31, NULL amount); a range from mid-March must
    # count the same March rows with or without the transform.
    spec = {"metrics": ["revenue"], "time": {"grain": "month", "range": {"start": "2026-03-15", "end": "2026-05-01"}}}
    plain = rows(fixture_model, fixture_db, spec)
    with_pop = rows(fixture_model, fixture_db, {**spec, "transforms": POP})
    assert [r[:2] for r in with_pop] == plain
