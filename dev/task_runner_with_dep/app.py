from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from graphgen import random_graph
from models import CountResult, Graph, RandomRequest, RunAllResult, RunRequest, ShortestResult
from runner import TaskGraph

DEFAULT_GRAPH: Graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_PATHS = 100     # count mode lists at most this many routes
MAX_NODES = 1000    # PUT /graph limits
MAX_EDGES = 10_000

app = FastAPI(title="Task Runner")

# The current graph: a read-only TaskGraph. Saving swaps in a new one with a single
# assignment, so a run that already holds the old one keeps a whole, consistent graph.
_current = TaskGraph(DEFAULT_GRAPH)


def current_graph() -> TaskGraph:
    """Dependency: the graph routes work on (tests can override it)."""
    return _current


def reset_graph() -> None:
    global _current
    _current = TaskGraph(DEFAULT_GRAPH)


def require_known(g: TaskGraph, *names: str) -> None:
    for name in names:
        if name not in g.nodes:
            raise HTTPException(404, f"unknown node: {name}")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX.read_text(encoding="utf-8")


@app.get("/graph")
def get_graph(g: TaskGraph = Depends(current_graph)) -> Graph:
    return g.to_dict()


@app.put("/graph")
def put_graph(new: Graph) -> Graph:
    global _current
    g = TaskGraph(new)
    if len(g.nodes) > MAX_NODES:
        raise HTTPException(413, f"graph has more than {MAX_NODES} nodes")
    if g.edge_count > MAX_EDGES:
        raise HTTPException(413, f"graph has more than {MAX_EDGES} edges")
    _current = g
    return g.to_dict()


@app.post("/graph/random")
def put_random_graph(req: RandomRequest | None = None) -> Graph:
    req = req or RandomRequest()
    return put_graph(random_graph(req.nodes, req.density, req.seed, req.cycle))


@app.post("/run")
def run_task(req: RunRequest, g: TaskGraph = Depends(current_graph)) -> RunAllResult | ShortestResult | CountResult:
    if req.mode == "all":
        require_known(g, req.start)
        order = g.run(req.start)
        return RunAllResult(ok=order is not False, order=order or None)

    require_known(g, req.start, req.end)
    if req.mode == "shortest":
        path = g.shortest_path(req.start, req.end)
        return ShortestResult(ok=path is not None, path=path)

    result = g.find_paths(req.start, req.end, MAX_PATHS)
    if result is False:
        return CountResult(ok=False, count=None, paths=None, truncated=False)
    count, paths = result
    return CountResult(ok=True, count=count, paths=paths, truncated=count > len(paths))
