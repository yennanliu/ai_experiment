"""B1: join paths over the declared join graph (tech design §3.4 step 2, §3.5)."""

from pathlib import Path

import pytest

from llm_bi.semantic import JoinPathError, load_model

MODEL = Path(__file__).resolve().parents[1] / "fixtures" / "model.yaml"


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL)


def hops(path):
    return [(s.from_table, s.to_table) for s in path]


def test_same_table_needs_no_join(model):
    assert model.join_path("orders", "orders") == []


def test_direct_many_to_one(model):
    path = model.join_path("orders", "customers")
    assert hops(path) == [("orders", "customers")]
    assert path[0].on == "orders.customer_id = customers.id"
    assert path[0].cardinality == "many_to_one"


def test_multi_hop(model):
    assert hops(model.join_path("order_items", "customers")) == [("order_items", "orders"), ("orders", "customers")]


def test_shortest_path_wins_over_longer_one(model):
    # orders → customer_stats directly, not orders → customers → customer_stats
    assert hops(model.join_path("orders", "customer_stats")) == [("orders", "customer_stats")]


def test_one_to_one_is_safe_in_both_directions(model):
    assert hops(model.join_path("customer_stats", "customers")) == [("customer_stats", "customers")]
    assert hops(model.join_path("customers", "customer_stats")) == [("customers", "customer_stats")]


def test_reverse_of_declared_join_uses_reverse_cardinality(model):
    with pytest.raises(JoinPathError) as e:
        model.join_path("customers", "orders")
    assert e.value.code == "fanout_join"


@pytest.mark.parametrize(
    "base, target",
    [("orders", "order_items"), ("orders", "products"), ("orders", "product_tags"), ("order_items", "product_tags")],
)
def test_fanout_paths_are_refused(model, base, target):
    with pytest.raises(JoinPathError) as e:
        model.join_path(base, target)
    assert e.value.code == "fanout_join"


def test_safe_path_preferred_when_a_fanout_path_also_exists(model):
    # order_items → products is many-to-one, even though products is also reachable via tags.
    assert hops(model.join_path("order_items", "products")) == [("order_items", "products")]


def test_unknown_or_unreachable_table(model, tmp_path):
    with pytest.raises(JoinPathError) as e:
        model.join_path("orders", "nope")
    assert e.value.code == "no_join_path"

    text = MODEL.read_text().replace("tables:\n", "tables:\n  islands:\n    primary_key: id\n", 1)
    (tmp_path / "m.yaml").write_text(text)
    with pytest.raises(JoinPathError) as e:
        load_model(tmp_path / "m.yaml").join_path("orders", "islands")
    assert e.value.code == "no_join_path"
