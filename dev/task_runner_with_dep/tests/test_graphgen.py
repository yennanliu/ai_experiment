"""Tests for the random graph generator."""

import pytest

from graphgen import node_name, random_graph
from runner import run


@pytest.mark.parametrize("i, name", [(0, "A"), (1, "B"), (25, "Z"), (26, "AA"), (27, "AB"), (51, "AZ"), (52, "BA")])
def test_node_name(i, name):
    assert node_name(i) == name


@pytest.mark.parametrize("n", [1, 2, 8, 26, 40])
def test_shape(n):
    g = random_graph(n, seed=1)
    assert list(g) == [node_name(i) for i in range(n)]
    for node, nexts in g.items():
        assert isinstance(nexts, list)
        assert len(nexts) == len(set(nexts))
        assert all(nxt in g for nxt in nexts)


def test_same_seed_same_graph():
    assert random_graph(10, seed=42) == random_graph(10, seed=42)


def test_different_seeds_differ():
    assert len({str(random_graph(10, seed=s)) for s in range(20)}) > 1


@pytest.mark.parametrize("seed", range(30))
def test_default_is_acyclic_and_all_reachable_from_a(seed):
    g = random_graph(12, seed=seed)
    order = run(g, "A")
    assert order is not False
    assert sorted(order) == sorted(g)


@pytest.mark.parametrize("seed", range(30))
def test_cycle_option_makes_a_reachable_cycle(seed):
    assert run(random_graph(12, seed=seed, cycle=True), "A") is False


def test_single_node():
    assert random_graph(1, seed=0) == {"A": []}
    assert random_graph(1, seed=0, cycle=True) == {"A": ["A"]}


def test_density_zero_is_a_tree():
    g = random_graph(10, density=0, seed=3)
    assert sum(len(v) for v in g.values()) == 9  # one parent per node


def test_density_one_is_complete():
    g = random_graph(6, density=1, seed=3)
    assert sum(len(v) for v in g.values()) == 15  # every i -> j with j > i


@pytest.mark.parametrize("kwargs", [{"n": 0}, {"n": -1}, {"n": 5, "density": -0.1}, {"n": 5, "density": 1.5}])
def test_invalid_args(kwargs):
    with pytest.raises(ValueError):
        random_graph(**kwargs)
