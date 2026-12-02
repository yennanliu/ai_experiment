"""Random graph generator for testing.

    uv run python graphgen.py --nodes 10 --density 0.3 --seed 1 [--cycle]
"""

import argparse
import json
import random


def node_name(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, 27 -> AB (spreadsheet style)."""
    name = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        name = chr(65 + r) + name
    return name


def random_graph(n: int, density: float = 0.3, seed: int | None = None,
                 cycle: bool = False) -> dict[str, list[str]]:
    """Random graph whose nodes are all reachable from "A".

    Every node after A gets one random earlier parent (so it is connected), then
    each other forward edge i -> j (i < j) is added with probability `density`.
    Forward-only edges mean no cycle. With cycle=True, one back edge goes from a
    node to one of its tree ancestors (or itself), which always closes a cycle.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0 <= density <= 1:
        raise ValueError("density must be between 0 and 1")
    rng = random.Random(seed)
    names = [node_name(i) for i in range(n)]
    edges = {i: set() for i in range(n)}
    parent = {0: None}
    for j in range(1, n):
        parent[j] = rng.randrange(j)
        edges[parent[j]].add(j)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                edges[i].add(j)
    graph = {names[i]: [names[j] for j in sorted(edges[i])] for i in range(n)}
    if cycle:
        j = rng.randrange(n)
        ancestors = [j]
        while parent[ancestors[-1]] is not None:
            ancestors.append(parent[ancestors[-1]])
        graph[names[j]].append(names[rng.choice(ancestors)])  # ancestor reaches j: cycle
    return graph


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Print a random task graph as JSON.")
    ap.add_argument("--nodes", type=int, default=8)
    ap.add_argument("--density", type=float, default=0.3)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cycle", action="store_true", help="add one cycle reachable from A")
    a = ap.parse_args()
    print(json.dumps(random_graph(a.nodes, a.density, a.seed, a.cycle)))
