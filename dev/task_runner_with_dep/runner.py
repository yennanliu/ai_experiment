"""Run a task and every task after it, in order.

Edge meaning: graph["A"] = ["B"] means A runs first, then B.
"""

from collections import deque
from collections.abc import Iterator
from itertools import islice


def _validate(graph, start) -> None:
    if not isinstance(graph, dict):
        raise ValueError("graph must be a dict of node -> list of next nodes")
    if not isinstance(start, str):
        raise ValueError("start must be a string")
    for node, nexts in graph.items():
        if not isinstance(node, str):
            raise ValueError(f"node name must be a string: {node!r}")
        if not isinstance(nexts, list):
            raise ValueError(f"next nodes of {node!r} must be a list")
        for nxt in nexts:
            if not isinstance(nxt, str):
                raise ValueError(f"next node of {node!r} must be a string: {nxt!r}")


def run(graph: dict[str, list[str]], start: str) -> list[str] | bool:
    """Return the run order (start first), or False if a reachable cycle exists.

    Kahn's algorithm on the part of the graph reachable from start: a task runs
    once every task pointing to it has run. Ties keep list order. No recursion,
    so long chains are fine.
    """
    _validate(graph, start)

    # 1. collect every task reachable from start
    reachable = {start}
    todo = [start]
    while todo:
        for nxt in graph.get(todo.pop(), []):
            if nxt not in reachable:
                reachable.add(nxt)
                todo.append(nxt)

    # 2. count incoming edges inside the reachable part
    indegree = dict.fromkeys(reachable, 0)
    for node in reachable:
        for nxt in graph.get(node, []):
            indegree[nxt] += 1

    # 3. run tasks whose incoming edges are all done
    order: list[str] = []
    ready = deque([start] if indegree[start] == 0 else [])
    while ready:
        node = ready.popleft()
        order.append(node)  # "run" the task
        for nxt in graph.get(node, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)

    # 4. tasks left over are stuck in a cycle
    return order if len(order) == len(reachable) else False


def shortest_path(graph: dict[str, list[str]], start: str, end: str) -> list[str] | None:
    """Fewest-steps path from start to end (BFS; ties keep list order), or None.

    Cycles are fine here: a shortest path never repeats a node.
    """
    _validate(graph, start)
    if not isinstance(end, str):
        raise ValueError("end must be a string")

    parent: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == end:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for nxt in graph.get(node, []):
            if nxt not in parent:
                parent[nxt] = node
                queue.append(nxt)
    return None


def count_paths(graph: dict[str, list[str]], start: str, end: str) -> int | bool:
    """Number of different routes from start to end, or False on a reachable cycle.

    Walks the run order from run(): each node passes its route count on to the
    nodes after it. Duplicate edges count once.
    """
    if not isinstance(end, str):
        raise ValueError("end must be a string")
    order = run(graph, start)
    if order is False:
        return False

    ways = dict.fromkeys(order, 0)
    ways[start] = 1
    for node in order:
        for nxt in dict.fromkeys(graph.get(node, [])):
            ways[nxt] += ways[node]
    return ways.get(end, 0)


def _iter_paths(graph: dict[str, list[str]], start: str, end: str) -> Iterator[list[str]]:
    """Yield every route from start to end, in list order (iterative DFS).

    Skips nodes already on the current route, so it always terminates.
    """
    stack = [[start]]
    while stack:
        path = stack.pop()
        if path[-1] == end:
            yield path
            continue
        nexts = [n for n in dict.fromkeys(graph.get(path[-1], [])) if n not in path]
        stack.extend(path + [n] for n in reversed(nexts))


def list_paths(graph: dict[str, list[str]], start: str, end: str,
               limit: int | None = None) -> list[list[str]] | bool:
    """Every route from start to end (at most `limit`), or False on a reachable cycle."""
    if not isinstance(end, str):
        raise ValueError("end must be a string")
    if run(graph, start) is False:
        return False
    return list(islice(_iter_paths(graph, start, end), limit))
