"""B3: randomly generated specs either fail validation with a known code, or
compile to SQL that runs and matches the reference evaluator (tech design §13)."""

import datetime as dt
import json
import sqlite3
from pathlib import Path

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from llm_bi.semantic.validator import ValidationFailed, validate
from tests.compile_helpers import NOW, run, same_rows
from tests.integration.reference_eval import Reference
from llm_bi.sql.compiler import compile_query

ROOT = Path(__file__).resolve().parents[2]
CODES = {c["code"] for c in json.loads((ROOT / "contract" / "error_codes.json").read_text())["codes"]}

BASES = {
    "orders": (["revenue", "order_count", "aov"], ["region", "status", "price_band", "order_amount", "cohort_month"]),
    "order_items": (["items_sold"], ["region", "status", "price_band", "product_category"]),
    "customers": (["customer_count"], ["region"]),
}
VALUES = {
    "region": ["North", "north", "South", "East"],
    "status": ["paid", "cancelled", "refunded"],
    "price_band": ["small", "medium", "large"],
    "product_category": ["tools", "toys"],
    "order_amount": [40, 100, 500, 1999.99, 2000],
}
OPS = ["=", "!=", "in", "not_in", "is_null", "is_not_null"]
NUM_OPS = OPS + [">", ">=", "<", "<=", "between"]


@st.composite
def specs(draw):
    base = draw(st.sampled_from(sorted(BASES)))
    metrics, dims = BASES[base]
    spec = {"metrics": draw(st.lists(st.sampled_from(metrics), min_size=1, max_size=3, unique=True))}
    spec["dimensions"] = draw(st.lists(st.sampled_from(dims), max_size=2, unique=True))
    filters = []
    for field in draw(st.lists(st.sampled_from([d for d in dims if d != "cohort_month"]), max_size=2, unique=True)):
        op = draw(st.sampled_from(NUM_OPS if field == "order_amount" else OPS))
        n = {"in": 2, "not_in": 1, "between": 2, "is_null": 0, "is_not_null": 0}.get(op, 1)
        values = sorted(draw(st.lists(st.sampled_from(VALUES[field]), min_size=n, max_size=n, unique=True)), key=str)
        filters.append({"field": field, "op": op, "values": values})
    spec["filters"] = filters
    if base != "order_items" and draw(st.booleans()):
        time = {"grain": draw(st.sampled_from(["week", "month", "quarter", "year"]))}
        if draw(st.booleans()):
            start = draw(st.dates(min_value=dt.date(2024, 1, 1), max_value=dt.date(2026, 12, 1)))
            end = draw(st.dates(min_value=start + dt.timedelta(days=1), max_value=dt.date(2027, 1, 1)))
            time["range"] = {"start": start.isoformat(), "end": end.isoformat()}
        spec["time"] = time
    transforms = []
    if draw(st.booleans()):
        transforms.append({"type": "pct_of_total", "metric": draw(st.sampled_from(spec["metrics"]))})
    if "time" in spec and draw(st.booleans()):
        transforms.append({"type": "period_over_period", "metric": draw(st.sampled_from(spec["metrics"]))})
    spec["transforms"] = transforms
    return spec


@pytest.fixture(scope="module")
def env(fixture_db_path, fixture_model):
    conn = sqlite3.connect(f"file:{fixture_db_path}?mode=ro", uri=True)
    return fixture_model, conn, Reference(sqlite3.connect(fixture_db_path))


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@given(spec=specs())
def test_random_specs(env, spec):
    model, conn, reference = env
    try:
        validated = validate(spec, model, now=NOW)
    except ValidationFailed as exc:
        assert {e.code for e in exc.errors} <= CODES
        assume(False)
        return
    query = compile_query(validated, model)
    actual = run(conn, query)
    expected = reference.evaluate(validated)
    assert same_rows(actual, expected, tol=1e-6), (spec, query.sql, actual, expected)
