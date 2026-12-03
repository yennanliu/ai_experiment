"""TaskGraph: a checked, read-only snapshot of a graph with the algorithms as methods."""

import json
from pathlib import Path

import pytest

import runner
from runner import TaskGraph, find_paths, run, shortest_path

EXAMPLES = json.loads((Path(__file__).parent.parent / "examples.json").read_text())
DIAMOND = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}


def test_methods():
    g = TaskGraph(DIAMOND)
    assert g.run("A") == ["A", "B", "C", "D"]
    assert g.shortest_path("A", "D") == ["A", "B", "D"]
    assert g.find_paths("A", "D") == (2, [["A", "B", "D"], ["A", "C", "D"]])
    assert g.find_paths("A", "D", limit=1) == (2, [["A", "B", "D"]])


def test_nodes_include_tasks_only_listed():
    assert TaskGraph({"A": ["B"]}).nodes == frozenset({"A", "B"})


def test_counts():
    g = TaskGraph({"A": ["B", "B", "C"], "B": []})
    assert len(g.nodes) == 3 and g.edge_count == 3


def test_to_dict_round_trips():
    raw = {"A": ["B", "B"], "C": [], "B": ["C"]}
    assert TaskGraph(raw).to_dict() == raw
    assert list(TaskGraph(raw).to_dict()) == ["A", "C", "B"]  # key order kept


def test_copies_its_input():
    raw = {"A": ["B"], "B": []}
    g = TaskGraph(raw)
    raw["A"].append("C")
    raw["Z"] = []
    assert g.to_dict() == {"A": ["B"], "B": []}
    assert g.run("A") == ["A", "B"]


def test_to_dict_is_a_copy():
    g = TaskGraph({"A": ["B"]})
    d = g.to_dict()
    d["A"].append("X")
    assert g.to_dict() == {"A": ["B"]}


def test_is_read_only():
    g = TaskGraph({"A": ["B"]})
    with pytest.raises(AttributeError):
        g.nodes = frozenset()
    with pytest.raises(AttributeError):
        g.extra = 1


@pytest.mark.parametrize("bad", [None, [], {"A": None}, {"A": [1]}, {1: []}])
def test_checks_graph_on_creation(bad):
    with pytest.raises(ValueError):
        TaskGraph(bad)


@pytest.mark.parametrize("call", [lambda g: g.run(None), lambda g: g.shortest_path("A", 1),
                                  lambda g: g.find_paths(None, "A")])
def test_checks_names(call):
    with pytest.raises(ValueError):
        call(TaskGraph(DIAMOND))


def test_graph_is_checked_once_for_many_calls(monkeypatch):
    calls = []
    real = runner._validate
    monkeypatch.setattr(runner, "_validate", lambda *a: calls.append(a) or real(*a))
    g = TaskGraph(DIAMOND)
    for _ in range(10):
        g.run("A")
        g.shortest_path("A", "D")
        g.find_paths("A", "D", limit=5)
    assert len(calls) == 1


@pytest.mark.parametrize("ex", EXAMPLES, ids=[e["name"] for e in EXAMPLES])
def test_methods_match_functions(ex):
    g, s, e = TaskGraph(ex["graph"]), ex["start"], ex["end"]
    assert g.run(s) == run(ex["graph"], s) == ex["all"]
    assert g.shortest_path(s, e) == shortest_path(ex["graph"], s, e) == ex["shortest"]
    assert g.find_paths(s, e) == find_paths(ex["graph"], s, e)
