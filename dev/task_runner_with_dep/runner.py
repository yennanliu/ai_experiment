"""Run a task and its dependencies in topological order."""

VISITING, DONE = 1, 2


def _validate(graph, start) -> None:
    if not isinstance(graph, dict):
        raise ValueError("graph must be a dict of node -> list of dependencies")
    if not isinstance(start, str):
        raise ValueError("start must be a string")
    for node, deps in graph.items():
        if not isinstance(node, str):
            raise ValueError(f"node name must be a string: {node!r}")
        if not isinstance(deps, list):
            raise ValueError(f"dependencies of {node!r} must be a list")
        for dep in deps:
            if not isinstance(dep, str):
                raise ValueError(f"dependency of {node!r} must be a string: {dep!r}")


def run(graph: dict[str, list[str]], start: str) -> list[str] | bool:
    """Return the executed order (dependencies first), or False on a cycle.

    Iterative DFS, so long chains do not hit Python's recursion limit.
    """
    _validate(graph, start)
    state: dict[str, int] = {start: VISITING}
    order: list[str] = []
    stack = [(start, iter(graph.get(start, [])))]

    while stack:
        node, deps = stack[-1]
        for dep in deps:
            if state.get(dep) == DONE:
                continue
            if state.get(dep) == VISITING:
                return False  # back edge: cycle
            state[dep] = VISITING
            stack.append((dep, iter(graph.get(dep, []))))
            break
        else:  # all dependencies done
            stack.pop()
            state[node] = DONE
            order.append(node)  # "run" the task

    return order
