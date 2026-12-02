"""B2: query spec validation (tech design §3.6).

Every validate-stage code in contract/error_codes.json must appear in
REJECT_CASES (checked by tests/test_error_code_coverage.py).
"""

import datetime as dt
from dataclasses import replace

import pytest

from llm_bi.semantic.validator import ValidationFailed, validate

TZ = dt.timezone(dt.timedelta(hours=8))
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=TZ)  # a Wednesday
BASE = {"metrics": ["revenue"]}


def run(model, spec, now=NOW):
    return validate(spec, model, now=now)


def errors(model, spec):
    with pytest.raises(ValidationFailed) as e:
        run(model, spec)
    return e.value.errors


def codes(model, spec):
    return {err.code for err in errors(model, spec)}


REJECT_CASES = [
    ("invalid_shape", {"metrics": "revenue"}),
    ("invalid_shape", {"metrics": []}),
    ("invalid_shape", {"metrics": ["revenue"], "colour": "red"}),
    ("unknown_metric", {"metrics": ["revnue"]}),
    ("unknown_dimension", {"metrics": ["revenue"], "dimensions": ["country"]}),
    ("too_many_dimensions", {"metrics": ["revenue"], "dimensions": ["region", "status", "price_band"]}),
    ("incompatible_metrics", {"metrics": ["revenue", "avg_orders_per_customer"]}),
    ("fanout_join", {"metrics": ["revenue"], "dimensions": ["product_tag"]}),
    ("fanout_join", {"metrics": ["customer_count"], "dimensions": ["status"]}),
    ("no_join_path", {"metrics": ["revenue"], "dimensions": ["island_name"]}),  # model gets a table with no joins (see test)
    ("unknown_filter_field", {"metrics": ["revenue"], "filters": [{"field": "revenue", "op": ">", "values": [5]}]}),
    ("unknown_filter_field", {"metrics": ["revenue"], "filters": [{"field": "colour", "op": "=", "values": ["red"]}]}),
    ("bad_filter_values", {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "between", "values": [1]}]}),
    ("bad_filter_values", {"metrics": ["revenue"], "filters": [{"field": "region", "op": "in", "values": []}]}),
    ("bad_filter_values", {"metrics": ["revenue"], "filters": [{"field": "region", "op": "is_null", "values": ["x"]}]}),
    ("bad_filter_values", {"metrics": ["revenue"], "filters": [{"field": "region", "op": "=", "values": ["East", "South"]}]}),
    ("op_not_allowed_for_type", {"metrics": ["revenue"], "filters": [{"field": "region", "op": ">", "values": ["North"]}]}),
    ("bad_value_type", {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": ">", "values": ["lots"]}]}),
    ("unknown_value", {"metrics": ["revenue"], "filters": [{"field": "region", "op": "=", "values": ["Mars"]}]}),
    ("no_time_column", {"metrics": ["items_sold"], "time": {"grain": "month"}}),
    ("unknown_time_range", {"metrics": ["revenue"], "time": {"range": "since_forever"}}),
    ("unknown_time_range", {"metrics": ["revenue"], "time": {"range": "last_0_days"}}),
    ("invalid_time_range", {"metrics": ["revenue"], "time": {"range": {"start": "2026-12-01", "end": "2026-11-01"}}}),
    ("invalid_time_range", {"metrics": ["revenue"], "time": {"range": {"start": "2026-11-01", "end": "2026-11-01"}}}),
    ("too_many_points", {"metrics": ["revenue"], "time": {"grain": "day", "range": "last_5_years"}}),
    ("too_many_points", {"metrics": ["revenue"], "dimensions": ["region"], "time": {"grain": "week", "range": "last_5_years"}}),
    ("sort_field_not_selected", {"metrics": ["revenue"], "sort": [{"field": "status", "dir": "asc"}]}),
    ("transform_invalid", {"metrics": ["revenue"], "time": {"grain": "month"}, "transforms": [{"type": "pct_of_total", "metric": "order_count"}]}),
    ("transform_needs_time", {"metrics": ["revenue"], "transforms": [{"type": "period_over_period", "metric": "revenue"}]}),
    ("metric_unavailable", {"metrics": ["revenue"]}),  # with a model that marks revenue unavailable (see test)
]


@pytest.mark.parametrize("code, spec", REJECT_CASES, ids=[f"{c}-{i}" for i, (c, _) in enumerate(REJECT_CASES)])
def test_rejects(fixture_model, code, spec):
    model = fixture_model
    if code == "metric_unavailable":
        model = replace(model, unavailable={"metric:revenue": "column orders.amount not found in data source"})
    if code == "no_join_path":
        from llm_bi.semantic import Dimension, Table

        model = replace(
            model,
            tables={**model.tables, "islands": Table("islands", ["id"])},
            dimensions={**model.dimensions, "island_name": Dimension("island_name", "islands.name", "islands", columns_used=frozenset({("islands", "name")}))},
        )
    found = codes(model, spec)
    assert code in found, found


def test_every_error_has_stage_message_and_path(fixture_model):
    for err in errors(fixture_model, {"metrics": ["revnue"], "dimensions": ["country"]}):
        assert err.stage == "validate"
        assert err.message
        assert err.path in {"metrics[0]", "dimensions[0]"}
        assert set(err.to_dict()) == {"stage", "code", "message", "suggestions", "path"}


def test_reports_all_errors_at_once(fixture_model):
    assert codes(fixture_model, {"metrics": ["revnue"], "dimensions": ["regoin"]}) == {"unknown_metric", "unknown_dimension"}


def test_suggests_closest_names(fixture_model):
    errs = {e.code: e for e in errors(fixture_model, {"metrics": ["revnue"], "dimensions": ["regoin"]})}
    assert errs["unknown_metric"].suggestions[0] == "revenue"
    assert errs["unknown_dimension"].suggestions[0] == "region"


def test_unavailable_message_carries_reason(fixture_model):
    model = replace(fixture_model, unavailable={"dimension:region": "column customers.region not found in data source"})
    (err,) = errors(model, {"metrics": ["revenue"], "dimensions": ["region"]})
    assert err.code == "metric_unavailable"
    assert "customers.region" in err.message


def test_shape_error_path(fixture_model):
    (err,) = errors(fixture_model, {"metrics": ["revenue"], "filters": [{"field": "region", "op": "~", "values": []}]})
    assert err.code == "invalid_shape"
    assert err.path == "filters[0].op"


def test_ambiguous_case_insensitive_value_is_rejected_with_both_options(fixture_model):
    (err,) = errors(fixture_model, {"metrics": ["revenue"], "filters": [{"field": "region", "op": "=", "values": ["NORTH"]}]})
    assert err.code == "unknown_value"
    assert set(err.suggestions) == {"North", "north"}


def test_too_many_points_suggests_a_coarser_grain(fixture_model):
    (err,) = errors(fixture_model, {"metrics": ["revenue"], "time": {"grain": "day", "range": "last_5_years"}})
    assert err.suggestions and err.suggestions[0] in {"week", "month"}


# --- normalization -------------------------------------------------------


def test_resolves_aliases(fixture_model):
    v = run(fixture_model, {"metrics": ["sales"], "dimensions": ["area"]})
    assert v.metrics == ["revenue"]
    assert v.dimensions == ["region"]


def test_fixes_value_case_when_unambiguous(fixture_model):
    v = run(fixture_model, {"metrics": ["revenue"], "filters": [{"field": "region", "op": "in", "values": ["east", "South"]}]})
    assert v.filters[0].values == ["East", "South"]


def test_exact_value_is_kept(fixture_model):
    v = run(fixture_model, {"metrics": ["revenue"], "filters": [{"field": "region", "op": "=", "values": ["north"]}]})
    assert v.filters[0].values == ["north"]


def test_number_values_are_coerced(fixture_model):
    v = run(fixture_model, {"metrics": ["revenue"], "filters": [{"field": "order_amount", "op": "between", "values": ["100", 500]}]})
    assert v.filters[0].values == [100, 500]


def test_resolves_relative_range_to_complete_months(fixture_model):
    v = run(fixture_model, {**BASE, "time": {"grain": "month", "range": "last_3_months"}})
    assert (v.time.start, v.time.end, v.time.grain) == (dt.date(2026, 9, 1), dt.date(2026, 12, 1), "month")


def test_grain_without_range_means_all_time(fixture_model):
    v = run(fixture_model, {**BASE, "time": {"grain": "year"}})
    assert (v.time.start, v.time.end) == (None, None)


def test_absolute_range_is_kept(fixture_model):
    v = run(fixture_model, {**BASE, "time": {"range": {"start": "2026-01-01", "end": "2026-02-01"}}})
    assert (v.time.start, v.time.end, v.time.grain) == (dt.date(2026, 1, 1), dt.date(2026, 2, 1), None)


def test_defaults(fixture_model):
    assert run(fixture_model, BASE).limit == 1000
    assert run(fixture_model, {**BASE, "limit": 5}).limit == 5
    timed = run(fixture_model, {**BASE, "dimensions": ["region"], "time": {"grain": "month", "range": "last_3_months"}})
    assert [(s.field, s.dir) for s in timed.sort] == [("month", "asc")]
    grouped = run(fixture_model, {**BASE, "dimensions": ["region"]})
    assert [(s.field, s.dir) for s in grouped.sort] == [("revenue", "desc")]
    assert run(fixture_model, BASE).sort == []


def test_sort_by_alias_and_time_bucket(fixture_model):
    v = run(fixture_model, {"metrics": ["sales"], "time": {"grain": "week"}, "sort": [{"field": "sales", "dir": "desc"}, {"field": "week", "dir": "asc"}]})
    assert [(s.field, s.dir) for s in v.sort] == [("revenue", "desc"), ("week", "asc")]


def test_duplicate_metrics_are_merged(fixture_model):
    assert run(fixture_model, {"metrics": ["revenue", "sales"]}).metrics == ["revenue"]


def test_base_table_and_needed_tables(fixture_model):
    v = run(fixture_model, {"metrics": ["items_sold"], "dimensions": ["region"]})
    assert v.base_table == "order_items"


def test_transforms_normalized(fixture_model):
    v = run(fixture_model, {"metrics": ["sales"], "dimensions": ["region"], "time": {"grain": "month", "range": "last_3_months"},
                            "transforms": [{"type": "period_over_period", "metric": "sales"}, {"type": "pct_of_total", "metric": "revenue"}]})
    assert [(t.type, t.metric) for t in v.transforms] == [("period_over_period", "revenue"), ("pct_of_total", "revenue")]


def test_to_spec_dict_is_the_contract_normalized_form(fixture_model):
    from tests.contract_helpers import validate_against

    v = run(fixture_model, {"metrics": ["sales"], "dimensions": ["area"], "time": {"grain": "month", "range": "last_3_months"},
                            "filters": [{"field": "region", "op": "in", "values": ["east"]}]})
    d = v.to_spec_dict()
    validate_against("query_spec", d)
    assert d == {
        "metrics": ["revenue"], "dimensions": ["region"],
        "time": {"grain": "month", "range": {"start": "2026-09-01", "end": "2026-12-01"}},
        "filters": [{"field": "region", "op": "in", "values": ["East"]}],
        "sort": [{"field": "month", "dir": "asc"}], "limit": 1000, "transforms": [],
    }


def test_all_time_spec_dict_has_no_range(fixture_model):
    d = run(fixture_model, {**BASE, "time": {"grain": "year"}}).to_spec_dict()
    assert d["time"] == {"grain": "year"}


def test_validate_is_pure(fixture_model):
    spec = {"metrics": ["sales"], "time": {"range": "last_3_months"}}
    original = {"metrics": ["sales"], "time": {"range": "last_3_months"}}
    run(fixture_model, spec)
    assert spec == original


def test_all_time_without_grain_is_no_time(fixture_model):
    model = fixture_model
    # Found in the real-LLM golden run: the model sends range "all_time" for "units sold by category",
    # and items_sold (order_items) has no time column.
    v = validate({"metrics": ["items_sold"], "dimensions": ["product_category"], "time": {"range": "all_time"}}, model, NOW)
    assert v.time is None and "time" not in v.to_spec_dict()
    with pytest.raises(ValidationFailed) as exc:
        validate({"metrics": ["items_sold"], "time": {"grain": "month", "range": "all_time"}}, model, NOW)
    assert [e.code for e in exc.value.errors] == ["no_time_column"]
