"""Independent checkers ("oracles") used by the unit tests and scripts/e2e.py.

They share no code with runner.py: cycles come from the stdlib's graphlib,
routes from brute-force listing. Slow, but obviously correct on small graphs.
"""

from graphlib import CycleError, TopologicalSorter


def reachable(graph, start):
    """Every task reachable from start, start included."""
    seen, todo = {start}, [start]
    while todo:
        for n in graph.get(todo.pop(), []):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


def has_cycle(graph, start):
    """True if a cycle is reachable from start."""
    sub = {n: graph.get(n, []) for n in reachable(graph, start)}
    try:
        tuple(TopologicalSorter(sub).static_order())
        return False
    except CycleError:
        return True


def simple_paths(graph, start, end):
    """Every route from start to end that never repeats a task (duplicate edges count once)."""
    paths, stack = [], [[start]]
    while stack:
        path = stack.pop()
        if path[-1] == end:
            paths.append(path)
            continue
        stack.extend(path + [n] for n in dict.fromkeys(graph.get(path[-1], [])) if n not in path)
    return paths


def is_path(graph, path, start, end):
    """True if path goes from start to end along edges of the graph."""
    return (bool(path) and path[0] == start and path[-1] == end
            and all(b in graph.get(a, []) for a, b in zip(path, path[1:])))


def assert_valid_order(graph, start, order):
    """Every reachable task runs once, start first, each task before the tasks after it."""
    assert order is not False, "expected an order, got False"
    assert len(order) == len(set(order)), "a task ran twice"
    assert set(order) == reachable(graph, start), "wrong set of tasks ran"
    assert order[0] == start, "start did not run first"
    pos = {n: i for i, n in enumerate(order)}
    for n in order:
        for nxt in graph.get(n, []):
            assert pos[n] < pos[nxt], f"{nxt} ran before {n}"
