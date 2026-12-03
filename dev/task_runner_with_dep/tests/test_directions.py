"""Test every mode from both directions: start -> end and end -> start.

Includes tasks that appear only in another task's list (like B in {"A": ["B"]}).
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from oracles import assert_valid_order, has_cycle, simple_paths
from runner import find_paths, run, shortest_path

EXAMPLES = json.loads((Path(__file__).parent.parent / "examples.json").read_text())


def nodes(graph):
    """Every task: keys plus tasks named only in a list, in first-seen order."""
    return list(dict.fromkeys([*graph, *(n for nexts in graph.values() for n in nexts)]))


def reverse(graph):
    """Flip every edge: A -> B becomes B -> A."""
    rev = {n: [] for n in nodes(graph)}
    for a, nexts in graph.items():
        for b in dict.fromkeys(nexts):
            rev[b].append(a)
    return rev


# ---------- {"A": ["B"]}, by hand ----------

AB = {"A": ["B"]}


def test_ab_run_all_both_directions():
    assert run(AB, "A") == ["A", "B"]
    assert run(AB, "B") == ["B"]


def test_ab_shortest_both_directions():
    assert shortest_path(AB, "A", "B") == ["A", "B"]
    assert shortest_path(AB, "B", "A") is None
    assert shortest_path(AB, "A", "A") == ["A"]
    assert shortest_path(AB, "B", "B") == ["B"]


def test_ab_count_both_directions():
    assert find_paths(AB, "A", "B") == (1, [["A", "B"]])
    assert find_paths(AB, "B", "A") == (0, [])
    assert find_paths(AB, "A", "A") == (1, [["A"]])
    assert find_paths(AB, "B", "B") == (1, [["B"]])


def test_ab_through_the_api_both_directions():
    app_module.reset_graph()
    c = TestClient(app_module.app)
    c.put("/graph", json=AB)
    post = lambda body: c.post("/run", json=body).json()
    assert post({"start": "A"}) == {"ok": True, "order": ["A", "B"]}
    assert post({"start": "B"}) == {"ok": True, "order": ["B"]}
    assert post({"start": "A", "mode": "shortest", "end": "B"}) == {"ok": True, "path": ["A", "B"]}
    assert post({"start": "B", "mode": "shortest", "end": "A"}) == {"ok": False, "path": None}
    assert post({"start": "A", "mode": "count", "end": "B"}) == {"ok": True, "count": 1, "paths": [["A", "B"]], "truncated": False}
    assert post({"start": "B", "mode": "count", "end": "A"}) == {"ok": True, "count": 0, "paths": [], "truncated": False}


def test_ab_reversed():
    ba = reverse(AB)
    assert ba == {"A": [], "B": ["A"]}
    assert run(ba, "B") == ["B", "A"]
    assert run(ba, "A") == ["A"]
    assert shortest_path(ba, "B", "A") == ["B", "A"]
    assert shortest_path(ba, "A", "B") is None


# ---------- more graphs, every ordered pair ----------

GRAPHS = {
    "single edge": {"A": ["B"]},
    "two-way edge (cycle)": {"A": ["B"], "B": ["A"]},
    "chain, last task only listed": {"A": ["B"], "B": ["C"]},
    "diamond, sink only listed": {"A": ["B", "C"], "B": ["D"], "C": ["D"]},
    "two roots into one task": {"A": ["C"], "B": ["C"], "C": ["D"]},
    "two separate parts": {"A": ["B"], "X": ["Y"], "Y": ["Z"]},
    "cycle with an exit and an entry": {"S": ["A"], "A": ["B"], "B": ["C", "A"], "C": ["D"]},
    "self-loop in the middle": {"A": ["B"], "B": ["B", "C"]},
    "duplicate edges": {"A": ["B", "B", "C"], "B": ["C", "C"]},
    "short and long route": {"A": ["B", "E"], "B": ["C"], "C": ["D"], "D": ["E"]},
    "3x3 grid": {"A": ["B", "D"], "B": ["C", "E"], "C": ["F"], "D": ["E", "G"],
                 "E": ["F", "H"], "F": ["I"], "G": ["H"], "H": ["I"]},
    "complete DAG on 6": {str(i): [str(j) for j in range(i + 1, 6)] for i in range(6)},
    **{f"example {e['name']}": e["graph"] for e in EXAMPLES},
}

CASES = [(name, g, s, e) for name, g in GRAPHS.items() for s in nodes(g) for e in nodes(g)]
IDS = [f"{name}: {s}->{e}" for name, _, s, e in CASES]


@pytest.mark.parametrize("name, graph, start, end", CASES, ids=IDS)
def test_every_pair_every_mode(name, graph, start, end):
    # all
    if has_cycle(graph, start):
        assert run(graph, start) is False
    else:
        assert_valid_order(graph, start, run(graph, start))

    # shortest
    routes = simple_paths(graph, start, end)
    path = shortest_path(graph, start, end)
    if routes:
        assert path in routes and len(path) == min(map(len, routes))
    else:
        assert path is None

    # count + routes
    result = find_paths(graph, start, end)
    if has_cycle(graph, start):
        assert result is False
    else:
        assert result[0] == len(routes)
        assert sorted(result[1]) == sorted(routes)


@pytest.mark.parametrize("name, graph, start, end", CASES, ids=IDS)
def test_reversed_graph_mirrors_routes(name, graph, start, end):
    """Routes s -> e in the graph are exactly routes e -> s in the reversed graph, read backwards."""
    rev = reverse(graph)
    forward = shortest_path(graph, start, end)
    backward = shortest_path(rev, end, start)
    assert (forward is None) == (backward is None)
    if forward:
        assert len(forward) == len(backward)

    fwd = find_paths(graph, start, end)
    bwd = find_paths(rev, end, start)
    if fwd is not False and bwd is not False:
        assert fwd[0] == bwd[0]
        assert sorted(fwd[1]) == sorted(p[::-1] for p in bwd[1])


@pytest.mark.parametrize("name, graph", list(GRAPHS.items()), ids=list(GRAPHS))
def test_api_every_pair_both_directions(name, graph):
    """Through the API: every task, including ones only listed, works as start and end."""
    app_module.reset_graph()
    c = TestClient(app_module.app)
    assert c.put("/graph", json=graph).status_code == 200
    for s in nodes(graph):
        assert c.post("/run", json={"start": s}).status_code == 200, s
        for e in nodes(graph):
            for mode in ("shortest", "count"):
                r = c.post("/run", json={"start": s, "mode": mode, "end": e})
                assert r.status_code == 200, (s, e, mode)
