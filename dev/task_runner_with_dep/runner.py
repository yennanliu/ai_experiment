"""Graph algorithms for the task runner.

Edge meaning: graph["A"] = ["B"] means A runs first, then B. A task that is
only named in a list (not a key) has no tasks after it.

Public functions check their input once, then call the unchecked helpers.
"""

from collections import deque
from itertools import islice

Graph = dict[str, list[str]]


def _validate(graph, *names) -> None:
    if not isinstance(graph, dict):
        raise ValueError("graph must be a dict of node -> list of next nodes")
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"node name must be a string: {name!r}")
    for node, nexts in graph.items():
        if not isinstance(node, str):
            raise ValueError(f"node name must be a string: {node!r}")
        if not isinstance(nexts, list):
            raise ValueError(f"next nodes of {node!r} must be a list")
        for nxt in nexts:
            if not isinstance(nxt, str):
                raise ValueError(f"next node of {node!r} must be a string: {nxt!r}")


def _order(graph: Graph, start: str) -> list[str] | bool:
    """Kahn's algorithm on the part reachable from start; False on a cycle."""
    reachable, todo = {start}, [start]
    while todo:
        for nxt in graph.get(todo.pop(), []):
            if nxt not in reachable:
                reachable.add(nxt)
                todo.append(nxt)

    indegree = dict.fromkeys(reachable, 0)
    for node in reachable:
        for nxt in graph.get(node, []):
            indegree[nxt] += 1

    order: list[str] = []
    ready = deque([start] if indegree[start] == 0 else [])
    while ready:
        node = ready.popleft()
        order.append(node)  # "run" the task
        for nxt in graph.get(node, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    return order if len(order) == len(reachable) else False  # leftovers are stuck in a cycle


def run(graph: Graph, start: str) -> list[str] | bool:
    """Run order from start (start first; a task runs once every task pointing to it
    has run; ties keep list order), or False if a cycle is reachable from start."""
    _validate(graph, start)
    return _order(graph, start)


def shortest_path(graph: Graph, start: str, end: str) -> list[str] | None:
    """Fewest-steps path from start to end (BFS; ties keep list order), or None.

    Cycles are fine here: a shortest path never repeats a node.
    """
    _validate(graph, start, end)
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


def find_paths(graph: Graph, start: str, end: str,
               limit: int | None = None) -> tuple[int, list[list[str]]] | bool:
    """(number of routes, the first `limit` routes in list order) from start to end,
    or False if a cycle is reachable from start. Duplicate edges count once."""
    _validate(graph, start, end)
    order = _order(graph, start)
    if order is False:
        return False

    # count: each task passes its number of routes on to the tasks after it
    ways = dict.fromkeys(order, 0)
    ways[start] = 1
    for node in order:
        for nxt in dict.fromkeys(graph.get(node, [])):
            ways[nxt] += ways[node]

    # tasks that can still reach end (walk the run order backwards)
    leads_to_end = {end} if end in ways else set()
    for node in reversed(order):
        if any(nxt in leads_to_end for nxt in graph.get(node, [])):
            leads_to_end.add(node)

    def routes():
        """DFS that only enters tasks leading to end, so every branch yields a route."""
        if start not in leads_to_end:
            return
        stack = [[start]]
        while stack:
            path = stack.pop()
            if path[-1] == end:
                yield path
                continue
            nexts = [n for n in dict.fromkeys(graph.get(path[-1], [])) if n in leads_to_end]
            stack.extend(path + [n] for n in reversed(nexts))

    return ways.get(end, 0), list(islice(routes(), limit))


def count_paths(graph: Graph, start: str, end: str) -> int | bool:
    """Number of routes from start to end, or False on a reachable cycle."""
    result = find_paths(graph, start, end, limit=0)
    return result if result is False else result[0]


def list_paths(graph: Graph, start: str, end: str, limit: int | None = None) -> list[list[str]] | bool:
    """The first `limit` routes from start to end, or False on a reachable cycle."""
    result = find_paths(graph, start, end, limit)
    return result if result is False else result[1]
