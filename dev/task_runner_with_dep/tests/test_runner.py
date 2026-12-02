from runner import run


def test_single_node():
    assert run({"A": []}, "A") == ["A"]


def test_chain():
    assert run({"A": ["B"], "B": ["C"], "C": []}, "A") == ["C", "B", "A"]


def test_diamond_runs_each_node_once():
    graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
    assert run(graph, "A") == ["D", "B", "C", "A"]


def test_only_reachable_nodes_run():
    graph = {"A": ["B"], "B": [], "X": ["A"]}
    assert run(graph, "A") == ["B", "A"]


def test_start_from_middle():
    graph = {"A": ["B"], "B": ["C"], "C": []}
    assert run(graph, "B") == ["C", "B"]


def test_self_loop_is_cycle():
    assert run({"A": ["A"]}, "A") is False


def test_two_node_cycle():
    assert run({"A": ["B"], "B": ["A"]}, "A") is False


def test_cycle_below_start():
    assert run({"A": ["B"], "B": ["C"], "C": ["B"]}, "A") is False


def test_unreachable_cycle_is_ignored():
    graph = {"A": [], "X": ["Y"], "Y": ["X"]}
    assert run(graph, "A") == ["A"]


def test_missing_dependency_is_leaf():
    assert run({"A": ["B"]}, "A") == ["B", "A"]
