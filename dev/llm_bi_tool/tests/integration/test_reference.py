"""B3: compiled SQL agrees with the naive Python reference evaluator."""

import pytest

from llm_bi.semantic.validator import validate
from tests.compile_helpers import NOW, compiled, run, same_rows
from tests.integration.reference_eval import Reference

SPECS = [
    {"metrics": ["revenue", "order_count", "aov"]},
    {"metrics": ["revenue", "aov"], "dimensions": ["region"]},
    {"metrics": ["order_count"], "dimensions": ["region", "status"]},
    {"metrics": ["revenue"], "dimensions": ["price_band"], "time": {"grain": "quarter"}},
    {"metrics": ["revenue"], "dimensions": ["cohort_month", "region"]},
    {"metrics": ["aov"], "time": {"grain": "month", "range": "last_12_months"}},
    {"metrics": ["revenue"], "time": {"grain": "week", "range": {"start": "2026-01-01", "end": "2026-12-03"}}},
    {"metrics": ["revenue"], "time": {"grain": "day", "range": "last_30_days"}},
    {"metrics": ["revenue"], "filters": [{"field": "status", "op": "not_in", "values": ["paid"]}]},
    {"metrics": ["order_count"], "dimensions": ["order_amount"]},
    {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "<", "values": [500]}, {"field": "region", "op": "is_not_null"}]},
    {"metrics": ["items_sold"], "dimensions": ["product_category", "region"]},
    {"metrics": ["items_sold"], "dimensions": ["status"]},
    {"metrics": ["customer_count"], "time": {"grain": "month"}},
    {"metrics": ["customer_count"], "dimensions": ["cohort_month"]},
    {"metrics": ["avg_orders_per_customer"], "dimensions": ["region"]},
]


@pytest.fixture(scope="module")
def reference(fixture_db_path):
    import sqlite3

    return Reference(sqlite3.connect(fixture_db_path))


@pytest.mark.parametrize("spec", SPECS, ids=range(len(SPECS)))
def test_matches_reference(fixture_model, fixture_db, reference, spec):
    expected = reference.evaluate(validate(spec, fixture_model, now=NOW))
    actual = run(fixture_db, compiled(fixture_model, spec))
    assert same_rows(actual, expected, tol=1e-6), (actual, expected)
