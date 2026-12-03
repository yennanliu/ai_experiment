"""Tests for the core runner: run(graph, start) -> order | False."""

import copy
import random
import time

import pytest

import runner
from oracles import assert_valid_order, has_cycle as has_reachable_cycle, reachable, simple_paths as all_simple_paths
from runner import count_paths, find_paths, list_paths, run, shortest_path


# ---------- helpers: shared independent oracles ----------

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


# ================= shortest_path(graph, start, end) =================

DIAMOND = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}


def test_shortest_same_node():
    assert shortest_path(DIAMOND, "A", "A") == ["A"]


def test_shortest_direct_edge():
    assert shortest_path(DIAMOND, "A", "B") == ["A", "B"]


def test_shortest_chain():
    assert shortest_path({"A": ["B"], "B": ["C"], "C": []}, "A", "C") == ["A", "B", "C"]


def test_shortest_tie_follows_list_order():
    assert shortest_path(DIAMOND, "A", "D") == ["A", "B", "D"]


def test_shortest_picks_short_over_long():
    graph = {"A": ["B", "E"], "B": ["C"], "C": ["D"], "D": ["E"], "E": []}
    assert shortest_path(graph, "A", "E") == ["A", "E"]


def test_shortest_short_path_listed_last():
    graph = {"A": ["B", "X"], "B": ["C"], "C": ["D"], "D": [], "X": ["D"]}
    assert shortest_path(graph, "A", "D") == ["A", "X", "D"]


def test_shortest_no_path():
    assert shortest_path(DIAMOND, "D", "A") is None


def test_shortest_disconnected():
    assert shortest_path({"A": [], "B": []}, "A", "B") is None


def test_shortest_end_missing_from_graph_keys():
    assert shortest_path({"A": ["B"]}, "A", "B") == ["A", "B"]


def test_shortest_unknown_end():
    assert shortest_path({"A": []}, "A", "Z") is None


def test_shortest_works_through_cycle():
    graph = {"A": ["B"], "B": ["C", "A"], "C": []}
    assert shortest_path(graph, "A", "C") == ["A", "B", "C"]


def test_shortest_back_to_start_in_cycle():
    graph = {"A": ["B"], "B": ["A"]}
    assert shortest_path(graph, "B", "A") == ["B", "A"]


def test_shortest_self_loop():
    assert shortest_path({"A": ["A", "B"], "B": []}, "A", "B") == ["A", "B"]


def test_shortest_long_chain():
    n = 5000
    graph = {str(i): [str(i + 1)] for i in range(n)}
    assert shortest_path(graph, "0", str(n)) == [str(i) for i in range(n + 1)]


@pytest.mark.parametrize("seed", range(100))
def test_shortest_random_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 9)
    graph = {str(i): [str(j) for j in range(n) if rng.random() < 0.25] for i in range(n)}
    a, b = str(rng.randrange(n)), str(rng.randrange(n))
    paths = all_simple_paths(graph, a, b)
    got = shortest_path(graph, a, b)
    if not paths:
        assert got is None
    else:
        assert got in paths
        assert len(got) == min(len(p) for p in paths)


def test_shortest_does_not_mutate_graph():
    graph = copy.deepcopy(DIAMOND)
    shortest_path(graph, "A", "D")
    assert graph == DIAMOND


@pytest.mark.parametrize("args", [(None, "A", "B"), ({"A": None}, "A", "B"),
                                  ({"A": []}, None, "A"), ({"A": []}, "A", None), ({"A": []}, "A", 1)])
def test_shortest_invalid_input(args):
    with pytest.raises(ValueError):
        shortest_path(*args)


# ================= count_paths(graph, start, end) =================

def test_count_same_node():
    assert count_paths(DIAMOND, "A", "A") == 1


def test_count_single_edge():
    assert count_paths(DIAMOND, "A", "B") == 1


def test_count_diamond():
    assert count_paths(DIAMOND, "A", "D") == 2


def test_count_no_path():
    assert count_paths(DIAMOND, "D", "A") == 0


def test_count_unknown_end():
    assert count_paths(DIAMOND, "A", "Z") == 0


def test_count_end_missing_from_graph_keys():
    assert count_paths({"A": ["B", "C"], "C": ["B"]}, "A", "B") == 2


def test_count_three_routes():
    graph = {"A": ["B", "C", "D"], "B": ["D"], "C": ["D"], "D": []}
    assert count_paths(graph, "A", "D") == 3


def test_count_stacked_diamonds_multiply():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": ["E", "F"], "E": ["G"], "F": ["G"], "G": []}
    assert count_paths(graph, "A", "G") == 4


def test_count_lattice():
    # 3x3 grid moving right or down: C(4, 2) = 6 routes corner to corner
    graph = {f"{r},{c}": ([f"{r},{c+1}"] if c < 2 else []) + ([f"{r+1},{c}"] if r < 2 else [])
             for r in range(3) for c in range(3)}
    assert count_paths(graph, "0,0", "2,2") == 6


def test_count_complete_dag():
    # i -> every j > i: 2^(n-2) routes from first to last
    n = 9
    graph = {str(i): [str(j) for j in range(i + 1, n)] for i in range(n)}
    assert count_paths(graph, "0", str(n - 1)) == 2 ** (n - 2)


def test_count_duplicate_edge_counts_once():
    assert count_paths({"A": ["B", "B"], "B": []}, "A", "B") == 1


def test_count_big_number():
    # 30 stacked diamonds: 2^30 routes, counted without enumerating them
    graph = {}
    for i in range(30):
        graph[f"n{i}"] = [f"l{i}", f"r{i}"]
        graph[f"l{i}"] = [f"n{i+1}"]
        graph[f"r{i}"] = [f"n{i+1}"]
    assert count_paths(graph, "n0", "n30") == 2 ** 30


def test_count_cycle_is_false():
    assert count_paths({"A": ["B"], "B": ["A", "C"], "C": []}, "A", "C") is False


def test_count_self_loop_is_false():
    assert count_paths({"A": ["A", "B"], "B": []}, "A", "B") is False


def test_count_unreachable_cycle_is_ignored():
    graph = {"A": ["B"], "B": [], "X": ["Y"], "Y": ["X"]}
    assert count_paths(graph, "A", "B") == 1


@pytest.mark.parametrize("seed", range(100))
def test_count_random_dag_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 10)
    graph = {str(i): [str(j) for j in range(i + 1, n) if rng.random() < 0.4] for i in range(n)}
    a, b = str(rng.randrange(n)), str(rng.randrange(n))
    assert count_paths(graph, a, b) == len(all_simple_paths(graph, a, b))


@pytest.mark.parametrize("seed", range(50))
def test_count_random_graph_cycle_rule(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 9)
    graph = {str(i): [str(j) for j in range(n) if rng.random() < 0.2] for i in range(n)}
    a, b = str(rng.randrange(n)), str(rng.randrange(n))
    got = count_paths(graph, a, b)
    if has_reachable_cycle(graph, a):
        assert got is False
    else:
        assert got == len(all_simple_paths(graph, a, b))


@pytest.mark.parametrize("args", [(None, "A", "B"), ({"A": None}, "A", "B"),
                                  ({"A": []}, None, "A"), ({"A": []}, "A", None), ({"A": []}, "A", 1)])
def test_count_invalid_input(args):
    with pytest.raises(ValueError):
        count_paths(*args)


# ================= list_paths(graph, start, end, limit) =================

def test_list_paths_diamond():
    assert list_paths(DIAMOND, "A", "D") == [["A", "B", "D"], ["A", "C", "D"]]


def test_list_paths_same_node():
    assert list_paths(DIAMOND, "A", "A") == [["A"]]


def test_list_paths_no_path():
    assert list_paths(DIAMOND, "D", "A") == []


def test_list_paths_follows_list_order():
    graph = {"A": ["C", "B"], "B": ["D"], "C": ["D"], "D": []}
    assert list_paths(graph, "A", "D") == [["A", "C", "D"], ["A", "B", "D"]]


def test_list_paths_short_and_long():
    graph = {"A": ["B", "E"], "B": ["C"], "C": ["D"], "D": ["E"], "E": []}
    assert list_paths(graph, "A", "E") == [["A", "B", "C", "D", "E"], ["A", "E"]]


def test_list_paths_duplicate_edge_once():
    assert list_paths({"A": ["B", "B"], "B": []}, "A", "B") == [["A", "B"]]


def test_list_paths_cycle_is_false():
    assert list_paths({"A": ["B"], "B": ["A", "C"], "C": []}, "A", "C") is False


def test_list_paths_unreachable_cycle_ignored():
    graph = {"A": ["B"], "B": [], "X": ["Y"], "Y": ["X"]}
    assert list_paths(graph, "A", "B") == [["A", "B"]]


def test_list_paths_limit():
    n = 9
    graph = {str(i): [str(j) for j in range(i + 1, n)] for i in range(n)}
    paths = list_paths(graph, "0", "8", limit=5)
    assert len(paths) == 5
    for p in paths:
        assert p[0] == "0" and p[-1] == "8"


def test_list_paths_limit_on_huge_count_is_fast():
    graph = {}
    for i in range(30):
        graph[f"n{i}"] = [f"l{i}", f"r{i}"]
        graph[f"l{i}"] = [f"n{i+1}"]
        graph[f"r{i}"] = [f"n{i+1}"]
    assert len(list_paths(graph, "n0", "n30", limit=100)) == 100


@pytest.mark.parametrize("seed", range(100))
def test_list_paths_random_matches_brute_force_and_count(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 10)
    graph = {str(i): [str(j) for j in range(i + 1, n) if rng.random() < 0.4] for i in range(n)}
    a, b = str(rng.randrange(n)), str(rng.randrange(n))
    paths = list_paths(graph, a, b)
    assert sorted(paths) == sorted(all_simple_paths(graph, a, b))
    assert len(paths) == count_paths(graph, a, b)
    assert len({tuple(p) for p in paths}) == len(paths)  # no duplicates


@pytest.mark.parametrize("args", [(None, "A", "B"), ({"A": None}, "A", "B"),
                                  ({"A": []}, None, "A"), ({"A": []}, "A", None)])
def test_list_paths_invalid_input(args):
    with pytest.raises(ValueError):
        list_paths(*args)


# ================= find_paths: count + routes in one pass (items 1, 5) =================

def dead_end_graph(k):
    """S -> n0 opens 2^k routes that never reach END; S -> END (listed last) is the only real route."""
    g = {"S": ["n0", "END"], "END": []}
    for i in range(k):
        g[f"n{i}"] = [f"l{i}", f"r{i}"]
        g[f"l{i}"] = [f"n{i+1}"]
        g[f"r{i}"] = [f"n{i+1}"]
    g[f"n{k}"] = []
    return g


def test_find_paths_diamond():
    assert find_paths(DIAMOND, "A", "D") == (2, [["A", "B", "D"], ["A", "C", "D"]])


def test_find_paths_limit():
    n = 9
    graph = {str(i): [str(j) for j in range(i + 1, n)] for i in range(n)}
    count, paths = find_paths(graph, "0", "8", limit=5)
    assert count == 2 ** 7 and len(paths) == 5


def test_find_paths_no_path():
    assert find_paths(DIAMOND, "D", "A") == (0, [])


def test_find_paths_cycle_is_false():
    assert find_paths({"A": ["B"], "B": ["A", "C"], "C": []}, "A", "C") is False


def test_find_paths_validates_once(monkeypatch):
    calls = []
    real = runner._validate
    monkeypatch.setattr(runner, "_validate", lambda *a: calls.append(a) or real(*a))
    find_paths(DIAMOND, "A", "D", limit=100)
    assert len(calls) == 1


def test_list_paths_skips_dead_ends():
    g = dead_end_graph(25)  # 33 million dead-end routes
    t = time.perf_counter()
    assert list_paths(g, "S", "END", limit=100) == [["S", "END"]]
    assert count_paths(g, "S", "END") == 1
    assert time.perf_counter() - t < 1


def test_list_paths_dead_ends_mixed_with_real_routes():
    g = dead_end_graph(20)
    g["n3"].append("END")  # 2^3 = 8 more real routes through the first 3 diamonds
    count, paths = find_paths(g, "S", "END", limit=100)
    assert count == 9 and len(paths) == 9
    assert sorted(paths) == sorted(all_simple_paths(g, "S", "END"))


@pytest.mark.parametrize("seed", range(100))
def test_find_paths_random_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 10)
    graph = {str(i): [str(j) for j in range(i + 1, n) if rng.random() < 0.4] for i in range(n)}
    a, b = str(rng.randrange(n)), str(rng.randrange(n))
    expected = all_simple_paths(graph, a, b)
    count, paths = find_paths(graph, a, b, limit=3)
    assert count == len(expected)
    assert len(paths) == min(3, len(expected))
    assert all(p in expected for p in paths)
