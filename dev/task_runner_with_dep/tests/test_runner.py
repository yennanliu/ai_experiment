"""Tests for the core runner: run(graph, start) -> order | False."""

import copy
import random
from graphlib import CycleError, TopologicalSorter

import pytest

from runner import run


# ---------- helpers ----------

def reachable(graph, start):
    seen, stack = set(), [start]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(graph.get(n, []))
    return seen


def assert_valid_order(graph, start, order):
    """Every reachable node runs exactly once, start first, each node before the nodes after it."""
    assert order is not False
    assert len(order) == len(set(order)), "a node ran twice"
    assert set(order) == reachable(graph, start)
    assert order[0] == start
    pos = {n: i for i, n in enumerate(order)}
    for n in order:
        for nxt in graph.get(n, []):
            assert pos[n] < pos[nxt], f"{nxt} ran before {n}"


def has_reachable_cycle(graph, start):
    """Oracle: stdlib graphlib on the reachable subgraph."""
    sub = {n: graph.get(n, []) for n in reachable(graph, start)}
    try:
        tuple(TopologicalSorter(sub).static_order())
        return False
    except CycleError:
        return True


# Edge meaning: graph["A"] = ["B"] means A runs first, then B.

# ---------- basic shapes ----------

def test_single_node():
    assert run({"A": []}, "A") == ["A"]


def test_chain():
    assert run({"A": ["B"], "B": ["C"], "C": []}, "A") == ["A", "B", "C"]


def test_diamond_runs_each_node_once():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
    assert run(graph, "A") == ["A", "B", "C", "D"]


def test_fan_out():
    graph = {"A": ["B", "C", "D", "E"], "B": [], "C": [], "D": [], "E": []}
    assert run(graph, "A") == ["A", "B", "C", "D", "E"]


def test_fan_in_shared_leaf():
    graph = {"A": ["B", "C", "D"], "B": ["Z"], "C": ["Z"], "D": ["Z"], "Z": []}
    assert run(graph, "A") == ["A", "B", "C", "D", "Z"]


def test_binary_tree():
    graph = {"A": ["B", "C"], "B": ["D", "E"], "C": ["F", "G"],
             "D": [], "E": [], "F": [], "G": []}
    assert run(graph, "A") == ["A", "B", "C", "D", "E", "F", "G"]


def test_order_follows_list_order():
    assert run({"A": ["C", "B"], "B": [], "C": []}, "A") == ["A", "C", "B"]


def test_only_reachable_nodes_run():
    graph = {"A": ["B"], "B": [], "X": ["A"]}
    assert run(graph, "A") == ["A", "B"]


def test_start_from_middle():
    graph = {"A": ["B"], "B": ["C"], "C": []}
    assert run(graph, "B") == ["B", "C"]


def test_start_from_leaf():
    graph = {"A": ["B"], "B": ["C"], "C": []}
    assert run(graph, "C") == ["C"]


def test_disconnected_components():
    graph = {"A": ["B"], "B": [], "X": ["Y"], "Y": []}
    assert run(graph, "X") == ["X", "Y"]


def test_next_node_missing_from_graph_is_leaf():
    assert run({"A": ["B"]}, "A") == ["A", "B"]


def test_start_not_in_graph_runs_alone():
    assert run({}, "A") == ["A"]


def test_duplicate_edge_runs_once():
    assert run({"A": ["B", "B"], "B": []}, "A") == ["A", "B"]


def test_redundant_edge_shortcut():
    # A goes to B and C directly, and B also goes to C: C must wait for B
    graph = {"A": ["B", "C"], "B": ["C"], "C": []}
    assert run(graph, "A") == ["A", "B", "C"]


def test_node_names_are_arbitrary_strings():
    graph = {"install deps": ["lint", "build app"], "lint": ["build app"], "build app": [], "": []}
    assert run(graph, "install deps") == ["install deps", "lint", "build app"]


def test_empty_string_node():
    assert run({"": []}, "") == [""]


# ---------- multiple paths ----------

def test_multiple_paths_to_same_node():
    # D is reachable via A→B→D, A→C→D and A→D
    graph = {"A": ["B", "C", "D"], "B": ["D"], "C": ["D"], "D": []}
    assert run(graph, "A") == ["A", "B", "C", "D"]


def test_long_and_short_path_to_same_node():
    # A→E directly and A→B→C→D→E
    graph = {"A": ["E", "B"], "B": ["C"], "C": ["D"], "D": ["E"], "E": []}
    assert run(graph, "A") == ["A", "B", "C", "D", "E"]


def test_stacked_diamonds():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"],
             "D": ["E", "F"], "E": ["G"], "F": ["G"], "G": []}
    order = run(graph, "A")
    assert order == ["A", "B", "C", "D", "E", "F", "G"]
    assert_valid_order(graph, "A", order)


def test_lattice_many_paths():
    # 3x3 grid, each cell goes to its right and down neighbour: many paths to (2,2)
    graph = {}
    for r in range(3):
        for c in range(3):
            deps = []
            if c < 2:
                deps.append(f"{r},{c+1}")
            if r < 2:
                deps.append(f"{r+1},{c}")
            graph[f"{r},{c}"] = deps
    order = run(graph, "0,0")
    assert len(order) == 9
    assert order[0] == "0,0" and order[-1] == "2,2"
    assert_valid_order(graph, "0,0", order)


def test_complete_dag():
    # node i goes to every node j > i: maximum number of edges
    n = 9
    graph = {str(i): [str(j) for j in range(i + 1, n)] for i in range(n)}
    assert run(graph, "0") == [str(i) for i in range(n)]


# ---------- cycles ----------

def test_self_loop_is_cycle():
    assert run({"A": ["A"]}, "A") is False


def test_self_loop_on_next_node():
    assert run({"A": ["B"], "B": ["B"]}, "A") is False


def test_two_node_cycle():
    assert run({"A": ["B"], "B": ["A"]}, "A") is False


def test_three_node_cycle():
    assert run({"A": ["B"], "B": ["C"], "C": ["A"]}, "A") is False


def test_cycle_below_start():
    assert run({"A": ["B"], "B": ["C"], "C": ["B"]}, "A") is False


def test_cycle_on_second_branch():
    # first branch is fine, the cycle is only found on the second
    graph = {"A": ["B", "C"], "B": [], "C": ["D"], "D": ["C"]}
    assert run(graph, "A") is False


def test_cycle_deep_in_diamond():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": ["E"], "E": ["B"]}
    assert run(graph, "A") is False


def test_large_cycle():
    n = 9
    graph = {str(i): [str((i + 1) % n)] for i in range(n)}
    assert run(graph, "0") is False


def test_two_separate_cycles():
    graph = {"A": ["B", "D"], "B": ["C"], "C": ["B"], "D": ["E"], "E": ["D"]}
    assert run(graph, "A") is False


def test_unreachable_cycle_is_ignored():
    graph = {"A": [], "X": ["Y"], "Y": ["X"]}
    assert run(graph, "A") == ["A"]


def test_cycle_above_start_is_ignored():
    # X→A and A is fine; the cycle X↔Y is not reachable from A
    graph = {"X": ["Y", "A"], "Y": ["X"], "A": ["B"], "B": []}
    assert run(graph, "A") == ["A", "B"]


def test_shared_node_is_not_a_cycle():
    # D is reached twice, but that is a diamond, not a cycle
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
    assert run(graph, "A") is not False


# ---------- bigger graphs ----------

def test_long_chain():
    n = 5000
    graph = {str(i): [str(i + 1)] for i in range(n)}
    graph[str(n)] = []
    order = run(graph, "0")
    assert order == [str(i) for i in range(n + 1)]


def test_long_chain_with_cycle_at_the_end():
    n = 5000
    graph = {str(i): [str(i + 1)] for i in range(n)}
    graph[str(n)] = [str(n - 10)]
    assert run(graph, "0") is False


def test_wide_fan_out():
    graph = {"root": [f"n{i}" for i in range(1000)]}
    order = run(graph, "root")
    assert len(order) == 1001 and order[0] == "root"


@pytest.mark.parametrize("seed", range(50))
def test_random_dag_gives_valid_order(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 30)
    # only edges i -> j with j > i, so it is always acyclic
    graph = {str(i): [str(j) for j in range(i + 1, n) if rng.random() < 0.3] for i in range(n)}
    start = str(rng.randrange(n))
    assert_valid_order(graph, start, run(graph, start))


@pytest.mark.parametrize("seed", range(100))
def test_random_graph_matches_graphlib(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 12)
    graph = {str(i): [str(j) for j in range(n) if rng.random() < 0.2] for i in range(n)}
    start = str(rng.randrange(n))
    order = run(graph, start)
    if has_reachable_cycle(graph, start):
        assert order is False
    else:
        assert_valid_order(graph, start, order)


# ---------- purity ----------

def test_does_not_mutate_graph():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
    before = copy.deepcopy(graph)
    run(graph, "A")
    assert graph == before


def test_does_not_mutate_graph_on_cycle():
    graph = {"A": ["B"], "B": ["A"]}
    before = copy.deepcopy(graph)
    run(graph, "A")
    assert graph == before


def test_repeated_runs_are_identical():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
    assert run(graph, "A") == run(graph, "A")


# ---------- invalid input ----------

@pytest.mark.parametrize("graph", [None, [], "A", 1, [["A", []]]])
def test_graph_must_be_a_dict(graph):
    with pytest.raises(ValueError):
        run(graph, "A")


@pytest.mark.parametrize("start", [None, 1, ["A"], {"A": []}])
def test_start_must_be_a_string(start):
    with pytest.raises(ValueError):
        run({"A": []}, start)


@pytest.mark.parametrize("deps", [None, "B", 1, {"B": []}, ("B",)])
def test_next_nodes_must_be_a_list(deps):
    with pytest.raises(ValueError):
        run({"A": deps, "B": []}, "A")


@pytest.mark.parametrize("dep", [None, 1, ["B"]])
def test_next_node_names_must_be_strings(dep):
    with pytest.raises(ValueError):
        run({"A": [dep]}, "A")


def test_bad_node_anywhere_in_graph_is_rejected():
    # the malformed entry is not reachable from A, but the graph is still invalid
    with pytest.raises(ValueError):
        run({"A": [], "X": None}, "A")
