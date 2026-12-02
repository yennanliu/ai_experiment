"""B1: loading semantic model YAML (tech design §3.1–3.3, §3.7)."""

import shutil
from pathlib import Path

import pytest

from llm_bi.semantic import SemanticModelError, load_model

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
MODEL = FIXTURES / "model.yaml"
BAD = FIXTURES / "bad_models"


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL)


# --- valid model ---------------------------------------------------------


def test_loads_tables_and_joins(model):
    orders = model.tables["orders"]
    assert orders.primary_key == ["id"]
    assert orders.time_column == "created_at"
    assert not orders.derived
    join = orders.joins["customers"]
    assert join.on == "orders.customer_id = customers.id"
    assert join.type == "many_to_one"
    assert model.tables["product_tags"].primary_key == ["product_id", "tag"]


def test_loads_derived_tables(model):
    stats = model.tables["customer_stats"]
    assert stats.derived
    assert "GROUP BY customer_id" in stats.sql
    assert stats.columns == ["customer_id", "first_order_at", "paid_orders", "lifetime_value"]
    assert stats.joins["customers"].type == "one_to_one"


def test_loads_dimensions(model):
    region = model.dimensions["region"]
    assert region.sql == "customers.region"
    assert region.table == "customers"
    assert region.sample_values is True
    assert region.aliases == ["area"]
    assert region.type is None  # inferred later from the data source (check_schema)
    assert "CASE WHEN" in model.dimensions["price_band"].sql


def test_loads_simple_and_ratio_metrics(model):
    revenue = model.metrics["revenue"]
    assert revenue.kind == "simple"
    assert revenue.table == "orders"
    assert revenue.sql == "SUM(orders.amount)"
    assert revenue.filters == ["orders.status = 'paid'"]
    assert revenue.additive is True
    assert revenue.format == "currency"
    aov = model.metrics["aov"]
    assert aov.kind == "ratio"
    assert (aov.numerator, aov.denominator) == ("revenue", "order_count")
    assert aov.table == "orders"  # taken from the numerator
    assert aov.additive is False
    assert aov.label == "AOV"           # optional display label
    assert revenue.label is None        # default: derived from the name


def test_resolves_aliases(model):
    assert model.resolve_metric("sales").name == "revenue"
    assert model.resolve_metric("revenue").name == "revenue"
    assert model.resolve_dimension("area").name == "region"
    assert model.resolve_metric("nope") is None
    assert model.resolve_dimension("nope") is None


def test_collects_tables_referenced_by_each_item(model):
    assert model.metrics["items_sold"].referenced_tables == {"order_items", "orders"}
    assert model.dimensions["cohort_month"].referenced_tables == {"customer_stats"}
    assert model.metrics["aov"].referenced_tables == {"orders"}


def test_version_and_hash(model):
    assert model.version == 1
    assert len(model.hash) == 64 and int(model.hash, 16) >= 0


# --- multi-file ----------------------------------------------------------


def test_directory_of_files_is_merged(tmp_path, model):
    text = MODEL.read_text()
    head, _, rest = text.partition("\ndimensions:")
    (tmp_path / "1_tables.yaml").write_text(head + "\n")
    (tmp_path / "2_rest.yaml").write_text("dimensions:" + rest)
    merged = load_model(tmp_path)
    assert set(merged.metrics) == set(model.metrics)
    assert set(merged.dimensions) == set(model.dimensions)
    assert merged.hash == model.hash


def test_empty_directory_is_an_error(tmp_path):
    with pytest.raises(SemanticModelError) as e:
        load_model(tmp_path)
    assert e.value.codes == {"no_model_files"}


# --- hashing -------------------------------------------------------------


def test_hash_ignores_formatting_and_key_order(tmp_path, model):
    import yaml

    from llm_bi.semantic.loader import parse_yaml

    data = parse_yaml(MODEL.read_text())
    reordered = {k: data[k] for k in reversed(list(data))}
    (tmp_path / "m.yaml").write_text("# a comment\n" + yaml.safe_dump(reordered, sort_keys=False, indent=4))
    assert load_model(tmp_path / "m.yaml").hash == model.hash


def test_hash_changes_with_a_definition(tmp_path, model):
    (tmp_path / "m.yaml").write_text(MODEL.read_text().replace('"SUM(orders.amount)"', '"SUM(orders.amount) * 1.0"'))
    assert load_model(tmp_path / "m.yaml").hash != model.hash


# --- errors --------------------------------------------------------------


@pytest.mark.parametrize(
    "name, code",
    [
        ("duplicate_name.yaml", "duplicate_name"),
        ("duplicate_key.yaml", "duplicate_key"),
        ("split_duplicate", "duplicate_name"),
        ("unknown_join_target.yaml", "unknown_join_target"),
        ("invalid_cardinality.yaml", "invalid_cardinality"),
        ("unknown_metric_ref.yaml", "unknown_metric_ref"),
        ("alias_conflict.yaml", "alias_conflict"),
        ("unknown_table.yaml", "unknown_table"),
        ("unqualified_column.yaml", "unqualified_column"),
        ("unknown_table_ref.yaml", "unknown_table_ref"),
        ("invalid_sql.yaml", "invalid_sql"),
        ("invalid_model.yaml", "invalid_model"),
        ("invalid_yaml.yaml", "invalid_yaml"),
        ("ratio_tables_differ.yaml", "ratio_tables_differ"),
        ("ambiguous_join_path.yaml", "ambiguous_join_path"),
    ],
)
def test_bad_model_gives_specific_error(name, code):
    with pytest.raises(SemanticModelError) as e:
        load_model(BAD / name)
    assert code in e.value.codes
    assert all(issue.message for issue in e.value.issues)


def test_every_bad_model_file_is_tested():
    tested = {
        "duplicate_name.yaml", "duplicate_key.yaml", "split_duplicate", "unknown_join_target.yaml",
        "invalid_cardinality.yaml", "unknown_metric_ref.yaml", "alias_conflict.yaml", "unknown_table.yaml",
        "unqualified_column.yaml", "unknown_table_ref.yaml", "invalid_sql.yaml", "invalid_model.yaml",
        "invalid_yaml.yaml", "ratio_tables_differ.yaml", "ambiguous_join_path.yaml",
    }
    assert {p.name for p in BAD.iterdir()} == tested


def test_reports_all_issues_at_once(tmp_path):
    shutil.copy(BAD / "unknown_table.yaml", tmp_path / "m.yaml")
    with (tmp_path / "m.yaml").open("a") as f:
        f.write('  broken:\n    table: orders\n    sql: "SUM(amount)"\n')
    with pytest.raises(SemanticModelError) as e:
        load_model(tmp_path / "m.yaml")
    assert {"unknown_table", "unqualified_column"} <= e.value.codes


def test_error_message_names_the_file_and_item():
    with pytest.raises(SemanticModelError) as e:
        load_model(BAD / "unknown_table.yaml")
    text = str(e.value)
    assert "unknown_table.yaml" in text and "refunds" in text


T = 'tables:\n  orders:\n    primary_key: id\n    joins:\n      customers: { on: "orders.customer_id = customers.id", type: many_to_one }\n  customers:\n    primary_key: id\n'
M = 'metrics:\n  revenue:\n    table: orders\n    sql: "SUM(orders.amount)"\n'


@pytest.mark.parametrize(
    "files, code",
    [
        ({"m.yaml": "- just\n- a list\n"}, "invalid_model"),
        ({"a.yaml": "version: 1\n" + T, "b.yaml": "version: 2\n" + M}, "invalid_model"),
        ({"m.yaml": T + M + "measures: {}\n"}, "invalid_model"),
        ({"m.yaml": T + "metrics: [revenue]\n"}, "invalid_model"),
        ({"m.yaml": T + M + "derived_tables:\n  orders:\n    primary_key: id\n    sql: SELECT 1 AS id\n"}, "duplicate_name"),
        ({"m.yaml": T.replace("orders.customer_id = customers.id", "orders.customer_id = shops.id") + M}, "unknown_table_ref"),
        ({"m.yaml": T + M + "dimensions:\n  shop:\n    sql: shops.name\n    table: shops\n"}, "unknown_table"),
        ({"m.yaml": T + "metrics:\n  revenue:\n    table: orders\n"}, "invalid_model"),
        ({"m.yaml": T + M + "  aov:\n    type: ratio\n    numerator: revenue\n    denominator: margin\n  margin:\n    type: ratio\n    numerator: revenue\n    denominator: revenue\n"}, "unknown_metric_ref"),
    ],
    ids=["top-level-list", "version-mismatch", "unknown-section", "section-not-mapping", "table-and-derived",
         "join-third-table", "dimension-unknown-table", "simple-metric-without-sql", "ratio-of-ratio"],
)
def test_smaller_model_errors(tmp_path, files, code):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    with pytest.raises(SemanticModelError) as e:
        load_model(tmp_path)
    assert code in e.value.codes


def test_empty_file_is_an_empty_section(tmp_path):
    (tmp_path / "a.yaml").write_text("version: 1\n" + T + M)
    (tmp_path / "b.yaml").write_text("")
    assert set(load_model(tmp_path).metrics) == {"revenue"}
