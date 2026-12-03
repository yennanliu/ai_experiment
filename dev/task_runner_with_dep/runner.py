"""Graph algorithms for the task runner.

Edge meaning: graph["A"] = ["B"] means A runs first, then B. A task that is
only named in a list (not a key) has no tasks after it.

TaskGraph checks and copies a graph once, then answers any number of queries.
It is read-only, so a caller can swap in a new one without disturbing queries
that are still running on the old one. The plain functions at the bottom
(run, shortest_path, ...) are one-off shortcuts: TaskGraph(graph).method(...).
"""

from collections import deque
from collections.abc import Mapping
from itertools import islice

Graph = dict[str, list[str]]


def _validate(graph) -> None:
    if not isinstance(graph, Mapping):
        raise ValueError("graph must be a dict of node -> list of next nodes")
    for node, nexts in graph.items():
        if not isinstance(node, str):
            raise ValueError(f"node name must be a string: {node!r}")
        if not isinstance(nexts, list):
            raise ValueError(f"next nodes of {node!r} must be a list")
        for nxt in nexts:
            if not isinstance(nxt, str):
                raise ValueError(f"next node of {node!r} must be a string: {nxt!r}")


def _check_names(*names) -> None:
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"node name must be a string: {name!r}")


class TaskGraph:
    """A checked, read-only graph with the task-runner algorithms as methods."""

    __slots__ = ("_edges", "nodes", "edge_count")

    def __init__(self, graph: Mapping[str, list[str]]):
        _validate(graph)
        edges = {node: tuple(nexts) for node, nexts in graph.items()}  # private copy
        object.__setattr__(self, "_edges", edges)
        object.__setattr__(self, "nodes", frozenset(edges).union(*edges.values()))
        object.__setattr__(self, "edge_count", sum(map(len, edges.values())))

    def __setattr__(self, name, value):
        raise AttributeError("TaskGraph is read-only; build a new one instead")

    def to_dict(self) -> Graph:
        return {node: list(nexts) for node, nexts in self._edges.items()}

    def _next(self, node: str) -> tuple[str, ...]:
        return self._edges.get(node, ())

    def _order(self, start: str) -> list[str] | bool:
        """Kahn's algorithm on the part reachable from start; False on a cycle."""
        reachable, todo = {start}, [start]
        while todo:
            for nxt in self._next(todo.pop()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    todo.append(nxt)

        indegree = dict.fromkeys(reachable, 0)
        for node in reachable:
            for nxt in self._next(node):
                indegree[nxt] += 1

        order: list[str] = []
        ready = deque([start] if indegree[start] == 0 else [])
        while ready:
            node = ready.popleft()
            order.append(node)  # "run" the task
            for nxt in self._next(node):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
        return order if len(order) == len(reachable) else False  # leftovers are stuck in a cycle

    def run(self, start: str) -> list[str] | bool:
        """Run order from start (start first; a task runs once every task pointing to it
        has run; ties keep list order), or False if a cycle is reachable from start."""
        _check_names(start)
        return self._order(start)

    def shortest_path(self, start: str, end: str) -> list[str] | None:
        """Fewest-steps path from start to end (BFS; ties keep list order), or None.

        Cycles are fine here: a shortest path never repeats a node.
        """
        _check_names(start, end)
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
            for nxt in self._next(node):
                if nxt not in parent:
                    parent[nxt] = node
                    queue.append(nxt)
        return None

    def find_paths(self, start: str, end: str,
                   limit: int | None = None) -> tuple[int, list[list[str]]] | bool:
        """(number of routes, the first `limit` routes in list order) from start to end,
        or False if a cycle is reachable from start. Duplicate edges count once."""
        _check_names(start, end)
        order = self._order(start)
        if order is False:
            return False

        # count: each task passes its number of routes on to the tasks after it
        ways = dict.fromkeys(order, 0)
        ways[start] = 1
        for node in order:
            for nxt in dict.fromkeys(self._next(node)):
                ways[nxt] += ways[node]

        # tasks that can still reach end (walk the run order backwards)
        leads_to_end = {end} if end in ways else set()
        for node in reversed(order):
            if any(nxt in leads_to_end for nxt in self._next(node)):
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
                nexts = [n for n in dict.fromkeys(self._next(path[-1])) if n in leads_to_end]
                stack.extend(path + [n] for n in reversed(nexts))

        return ways.get(end, 0), list(islice(routes(), limit))


# ---------- one-off shortcuts ----------

def run(graph: Graph, start: str) -> list[str] | bool:
    return TaskGraph(graph).run(start)


def shortest_path(graph: Graph, start: str, end: str) -> list[str] | None:
    return TaskGraph(graph).shortest_path(start, end)


def find_paths(graph: Graph, start: str, end: str,
               limit: int | None = None) -> tuple[int, list[list[str]]] | bool:
    return TaskGraph(graph).find_paths(start, end, limit)


def count_paths(graph: Graph, start: str, end: str) -> int | bool:
    """Number of routes from start to end, or False on a reachable cycle."""
    result = find_paths(graph, start, end, limit=0)
    return result if result is False else result[0]


def list_paths(graph: Graph, start: str, end: str, limit: int | None = None) -> list[list[str]] | bool:
    """The first `limit` routes from start to end, or False on a reachable cycle."""
    result = find_paths(graph, start, end, limit)
    return result if result is False else result[1]
