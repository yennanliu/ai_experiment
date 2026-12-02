"""Run a task and its dependencies in topological order."""

VISITING, DONE = 1, 2


def run(graph: dict[str, list[str]], start: str) -> list[str] | bool:
    """Return the executed order (dependencies first), or False on a cycle."""
    state: dict[str, int] = {}
    order: list[str] = []

    def visit(node: str) -> bool:
        if state.get(node) == DONE:
            return True
        if state.get(node) == VISITING:
            return False  # back edge: cycle
        state[node] = VISITING
        for dep in graph.get(node, []):
            if not visit(dep):
                return False
        state[node] = DONE
        order.append(node)  # "run" the task
        return True

    return order if visit(start) else False
