"""B5: structural diff of two report documents and the change summary (tech design §7)."""

import pytest

from llm_bi.store.diff import diff_docs, summarize
from tests.contract_helpers import validate_against
from tests.store_helpers import AOV, REVENUE, chart, doc

C3 = {**chart(AOV, title="Orders"), "id": "c_0003"}


def kinds(changes):
    return [(c["kind"], c["chart_id"]) for c in changes]


def test_identical_docs_have_no_changes():
    assert diff_docs(doc(), doc()) == []
    assert summarize([]) == "No changes"


def test_chart_added_and_removed():
    added = diff_docs(doc(charts=[REVENUE]), doc(charts=[REVENUE, AOV]))
    assert added == [{"kind": "chart_added", "chart_id": "c_91b0", "text": "Added chart 'Average order value'"}]
    removed = diff_docs(doc(charts=[REVENUE, AOV]), doc(charts=[REVENUE]))
    assert removed == [{"kind": "chart_removed", "chart_id": "c_91b0", "text": "Removed chart 'Average order value'"}]


def test_viz_type_change():
    changes = diff_docs(doc(), doc(charts=[chart(REVENUE, type="line")]))
    assert changes == [{"kind": "chart_changed", "chart_id": "c_7f3a", "text": "Chart 'Revenue by region': type bar → line"}]


@pytest.mark.parametrize(
    "changes, text",
    [
        ({"title": "Sales by region"}, "Chart 'Revenue by region': renamed to 'Sales by region'"),
        ({"metrics": ["revenue", "order_count"]}, "Chart 'Revenue by region': metrics revenue → revenue, order count"),
        ({"dimensions": None}, "Chart 'Revenue by region': dimensions region → none"),
        ({"time": {"grain": "week", "range": "last_3_months"}}, "Chart 'Revenue by region': time month, last 3 months → week, last 3 months"),
        ({"time": {"grain": "month", "range": {"start": "2026-01-01", "end": "2026-02-01"}}},
         "Chart 'Revenue by region': time month, last 3 months → month, 2026-01-01 to 2026-01-31"),
        ({"filters": [{"field": "region", "op": "=", "values": ["East"]}]}, "Chart 'Revenue by region': filters changed"),
        ({"sort": [{"field": "revenue", "dir": "desc"}]}, "Chart 'Revenue by region': sort changed"),
        ({"limit": 5}, "Chart 'Revenue by region': limit none → 5"),
        ({"transforms": [{"type": "pct_of_total", "metric": "revenue"}]}, "Chart 'Revenue by region': transforms changed"),
        ({"stacked": True}, "Chart 'Revenue by region': chart options changed"),
        ({"type": "line", "metrics": ["aov"]}, "Chart 'Revenue by region': type bar → line, metrics revenue → aov"),
    ],
)
def test_chart_changes(changes, text):
    result = diff_docs(doc(), doc(charts=[chart(REVENUE, **changes)]))
    assert [c["text"] for c in result] == [text]
    assert result[0]["kind"] == "chart_changed"


def test_move_reports_only_the_moved_chart():
    before = doc(charts=[REVENUE, AOV, C3])
    after = doc(charts=[C3, REVENUE, AOV])
    changes = diff_docs(before, after)
    assert changes == [{"kind": "chart_moved", "chart_id": "c_0003", "text": "Moved chart 'Orders' from position 3 to 1"}]


def test_rename_and_description():
    changes = diff_docs(doc(), doc(name="Sales", description="New"))
    assert changes == [
        {"kind": "renamed", "chart_id": None, "text": "Renamed 'Sales Overview' → 'Sales'"},
        {"kind": "description_changed", "chart_id": None, "text": "Description changed"},
    ]


def test_missing_description_equals_empty():
    assert diff_docs(doc(description=None), doc(description="")) == []


def test_order_of_changes_is_report_then_charts_in_new_order():
    before = doc(charts=[REVENUE, AOV])
    after = doc(name="X", charts=[chart(AOV, type="table"), C3])
    assert kinds(diff_docs(before, after)) == [
        ("renamed", None), ("chart_removed", "c_7f3a"), ("chart_changed", "c_91b0"), ("chart_added", "c_0003"),
    ]


def test_summary_joins_texts():
    changes = diff_docs(doc(), doc(charts=[chart(REVENUE, type="line"), AOV]))
    assert summarize(changes) == "Chart 'Revenue by region': type bar → line; Added chart 'Average order value'"


def test_diff_payload_matches_contract():
    changes = diff_docs(doc(charts=[REVENUE, AOV]), doc(name="X", description="", charts=[C3, chart(REVENUE, type="pie")]))
    validate_against("diff", {"report_id": 1, "from": 1, "to": 2, "changes": changes})
