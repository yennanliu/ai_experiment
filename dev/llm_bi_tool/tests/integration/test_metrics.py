"""B3: compiled SQL on the fixture DB equals hand-computed answers (tests/fixtures/expected.yaml)."""

from pathlib import Path

import pytest
import yaml

from tests.compile_helpers import compiled, run, same_rows

CASES = yaml.safe_load((Path(__file__).resolve().parents[1] / "fixtures" / "expected.yaml").read_text())["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_expected_numbers(fixture_model, fixture_db, case):
    actual = run(fixture_db, compiled(fixture_model, case["spec"]))
    assert same_rows(actual, case["rows"], ordered=case.get("ordered", False)), actual


def test_every_metric_and_dimension_is_covered():
    import itertools

    specs = [c["spec"] for c in CASES]
    metrics = set(itertools.chain.from_iterable(s["metrics"] for s in specs))
    dims = set(itertools.chain.from_iterable(s.get("dimensions", []) for s in specs))
    dims |= {f["field"] for s in specs for f in s.get("filters", [])}
    assert metrics == {"revenue", "order_count", "aov", "items_sold", "customer_count", "avg_orders_per_customer"}
    assert dims >= {"region", "status", "price_band", "order_amount", "cohort_month", "product_category"}
