"""B4: result checks (FR-4.8). Each warning code has a test."""

import pytest

from llm_bi.checks import check_result, reconcile
from llm_bi.sql.compiler import OutputColumn

MONTH = OutputColumn("month", "Month", "time", "date")
REGION = OutputColumn("region", "Region", "dimension", "string")
REVENUE = OutputColumn("revenue", "Revenue", "metric", "number", "currency")
SHARE = OutputColumn("revenue_pct_of_total", "Revenue % of total", "transform", "number", "percent")


def codes(warnings):
    return [w.code for w in warnings]


def test_clean_result_has_no_warnings():
    rows = [["2026-09-01", "North", 10.0], ["2026-09-01", "South", 5.0]]
    assert check_result([MONTH, REGION, REVENUE], rows, truncated=False) == []


def test_empty_result():
    (w,) = check_result([REGION, REVENUE], [], truncated=False, range_text="2026-09-01 to 2026-11-30")
    assert w.code == "empty_result"
    assert "2026-09-01 to 2026-11-30" in w.message


def test_truncated_with_total():
    (w,) = check_result([REGION, REVENUE], [["North", 1.0], ["South", 2.0]], truncated=True, total_rows_hint=1234)
    assert w.message == "Showing the first 2 of 1,234 rows."


def test_truncated():
    (w,) = check_result([REGION, REVENUE], [["North", 1.0]], truncated=True, total_rows_hint=None)
    assert w.code == "truncated"


def test_null_metric_counts_values_and_names_column():
    (w,) = check_result([REGION, REVENUE], [["North", None], ["South", None], ["East", 1.0]], truncated=False)
    assert w.code == "null_metric"
    assert w.column == "revenue"
    assert "2 values of Revenue" in w.message


def test_share_over_100():
    (w,) = check_result([REGION, REVENUE, SHARE], [["North", 1.0, 0.6], ["South", 1.0, 1.2]], truncated=False)
    assert w.code == "share_over_100"
    assert w.column == "revenue_pct_of_total"


def test_share_exactly_100_is_fine():
    assert check_result([REGION, SHARE], [["North", 1.0]], truncated=False) == []


def test_duplicate_group_keys():
    (w,) = check_result([MONTH, REGION, REVENUE], [["2026-09-01", "North", 1.0], ["2026-09-01", "North", 2.0]], truncated=False)
    assert w.code == "duplicate_group_keys"


def test_reconciliation_mismatch():
    (w,) = reconcile([REGION, REVENUE], [["North", 10.0], ["South", 5.0]], {"revenue": 12.0})
    assert w.code == "reconciliation_mismatch"
    assert w.column == "revenue"
    assert "15" in w.message and "12" in w.message


@pytest.mark.parametrize("total, rows", [(15.0, [["N", 10.0], ["S", 5.0]]), (15.004, [["N", 10.0], ["S", 5.0]]), (None, [["N", None]]), (0, [])])
def test_reconciliation_ok(total, rows):
    assert reconcile([REGION, REVENUE], rows, {"revenue": total}) == []


def test_warning_to_dict_matches_contract():
    for w in check_result([REGION, REVENUE], [["North", None]], truncated=True):
        assert set(w.to_dict()) == {"code", "message", "column"}
