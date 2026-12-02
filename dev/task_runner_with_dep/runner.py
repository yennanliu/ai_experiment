"""Run a task and every task after it, in order.

Edge meaning: graph["A"] = ["B"] means A runs first, then B.
"""

from collections import deque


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
