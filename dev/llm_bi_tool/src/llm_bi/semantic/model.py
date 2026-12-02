"""In-memory semantic model (tech design §3.2).

Built once by the loader, then copied (never mutated) by check_schema to
record what is available in the current data source.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

SAFE_CARDINALITIES = ("many_to_one", "one_to_one")
REVERSE = {"many_to_one": "one_to_many", "one_to_many": "many_to_one", "one_to_one": "one_to_one"}


@dataclass(frozen=True)
class Join:
    from_table: str
    to_table: str
    on: str
    type: str
    columns: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class JoinStep:
    from_table: str
    to_table: str
    on: str
    cardinality: str
    declared: Join


@dataclass(frozen=True)
class Table:
    name: str
    primary_key: list[str]
    time_column: str | None = None
    joins: dict[str, Join] = field(default_factory=dict)
    derived: bool = False
    sql: str | None = None
    columns: list[str] | None = None
    description: str = ""


@dataclass(frozen=True)
class Dimension:
    name: str
    sql: str
    table: str
    type: str | None = None
    description: str = ""
    label: str | None = None
    sample_values: bool = False
    aliases: list[str] = field(default_factory=list)
    columns_used: frozenset[tuple[str, str]] = frozenset()
    values: list[str] | None = None

    @property
    def referenced_tables(self) -> frozenset[str]:
        return frozenset(t for t, _ in self.columns_used) | {self.table}


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str  # simple | ratio
    table: str
    sql: str | None = None
    filters: list[str] = field(default_factory=list)
    additive: bool = False
    format: str | None = None
    description: str = ""
    label: str | None = None
    aliases: list[str] = field(default_factory=list)
    numerator: str | None = None
    denominator: str | None = None
    columns_used: frozenset[tuple[str, str]] = frozenset()

    @property
    def referenced_tables(self) -> frozenset[str]:
        return frozenset(t for t, _ in self.columns_used) | {self.table}


class JoinPathError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class SemanticModel:
    version: int | None
    hash: str
    tables: dict[str, Table]
    dimensions: dict[str, Dimension]
    metrics: dict[str, Metric]
    #: "kind:name" -> reason; kinds: table, time_column, join, metric, dimension
    unavailable: dict[str, str] = field(default_factory=dict)
    #: table -> column names, filled by check_schema
    columns: dict[str, list[str]] = field(default_factory=dict)

    # --- names ------------------------------------------------------------

    def resolve_metric(self, name: str) -> Metric | None:
        return _resolve(self.metrics, name)

    def resolve_dimension(self, name: str) -> Dimension | None:
        return _resolve(self.dimensions, name)

    # --- availability -----------------------------------------------------

    def is_available(self, kind: str, name: str) -> bool:
        return f"{kind}:{name}" not in self.unavailable

    def unavailable_reason(self, kind: str, name: str) -> str | None:
        return self.unavailable.get(f"{kind}:{name}")

    # --- joins ------------------------------------------------------------

    def edges(self) -> dict[str, list[JoinStep]]:
        """Both directions of every declared, available join."""
        graph: dict[str, list[JoinStep]] = {name: [] for name in self.tables}
        for table in self.tables.values():
            for join in table.joins.values():
                if not self.is_available("join", f"{join.from_table}->{join.to_table}"):
                    continue
                graph[join.from_table].append(JoinStep(join.from_table, join.to_table, join.on, join.type, join))
                graph.setdefault(join.to_table, []).append(
                    JoinStep(join.to_table, join.from_table, join.on, REVERSE[join.type], join)
                )
        return graph

    def join_path(self, from_table: str, to_table: str) -> list[JoinStep]:
        """Shortest path using only many-to-one / one-to-one steps.

        Raises JoinPathError("fanout_join") if the table is only reachable
        through a one-to-many step (rows would be counted more than once),
        and JoinPathError("no_join_path") if it is not reachable at all.
        """
        if from_table not in self.tables or to_table not in self.tables:
            raise JoinPathError("no_join_path", f"no join path from {from_table} to {to_table}")
        if from_table == to_table:
            return []
        graph = self.edges()
        path = _bfs(graph, from_table, to_table, safe_only=True)
        if path is not None:
            return path
        if _bfs(graph, from_table, to_table, safe_only=False) is not None:
            raise JoinPathError(
                "fanout_join",
                f"{to_table} can only be reached from {from_table} through a one-to-many join, "
                "which would count rows more than once",
            )
        raise JoinPathError("no_join_path", f"no join path from {from_table} to {to_table}")


def _resolve(items: dict, name: str):
    if name in items:
        return items[name]
    for item in items.values():
        if name in item.aliases:
            return item
    return None


def _bfs(graph: dict[str, list[JoinStep]], start: str, goal: str, safe_only: bool) -> list[JoinStep] | None:
    queue: deque[tuple[str, list[JoinStep]]] = deque([(start, [])])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        for step in graph.get(node, []):
            if safe_only and step.cardinality not in SAFE_CARDINALITIES:
                continue
            if step.to_table in seen:
                continue
            next_path = path + [step]
            if step.to_table == goal:
                return next_path
            seen.add(step.to_table)
            queue.append((step.to_table, next_path))
    return None


def count_shortest_safe_paths(graph: dict[str, list[JoinStep]], start: str, goal: str) -> int:
    """Number of distinct shortest safe paths (used to reject ambiguous models)."""
    dist = {start: 0}
    ways = {start: 1}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for step in graph.get(node, []):
            if step.cardinality not in SAFE_CARDINALITIES:
                continue
            nxt = step.to_table
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                ways[nxt] = ways[node]
                queue.append(nxt)
            elif dist[nxt] == dist[node] + 1:
                ways[nxt] += ways[node]
    return ways.get(goal, 0)
