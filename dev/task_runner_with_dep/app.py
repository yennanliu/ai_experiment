from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from graphgen import random_graph
from models import CountResult, Graph, RandomRequest, RunAllResult, RunRequest, ShortestResult
from runner import find_paths, run, shortest_path

DEFAULT_GRAPH: Graph = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_PATHS = 100     # count mode lists at most this many routes
MAX_NODES = 1000    # PUT /graph limits
MAX_EDGES = 10_000

app = FastAPI(title="Task Runner")
graph: Graph = {}


def reset_graph() -> None:
    graph.clear()
    graph.update({k: list(v) for k, v in DEFAULT_GRAPH.items()})


reset_graph()


def known_nodes(g: Graph) -> set[str]:
    """Keys plus tasks named only in a list."""
    return set(g).union(*g.values())


def require_known(*names: str) -> None:
    known = known_nodes(graph)
    for name in names:
        if name not in known:
            raise HTTPException(404, f"unknown node: {name}")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX.read_text(encoding="utf-8")


@app.get("/graph")
def get_graph() -> Graph:
    return graph


@app.put("/graph")
def put_graph(new: Graph) -> Graph:
    if len(known_nodes(new)) > MAX_NODES:
        raise HTTPException(413, f"graph has more than {MAX_NODES} nodes")
    if sum(map(len, new.values())) > MAX_EDGES:
        raise HTTPException(413, f"graph has more than {MAX_EDGES} edges")
    graph.clear()
    graph.update(new)
    return graph


@app.post("/graph/random")
def put_random_graph(req: RandomRequest | None = None) -> Graph:
    req = req or RandomRequest()
    return put_graph(random_graph(req.nodes, req.density, req.seed, req.cycle))


@app.post("/run")
def run_task(req: RunRequest) -> RunAllResult | ShortestResult | CountResult:
    if req.mode == "all":
        require_known(req.start)
        order = run(graph, req.start)
        return RunAllResult(ok=order is not False, order=order or None)

    require_known(req.start, req.end)
    if req.mode == "shortest":
        path = shortest_path(graph, req.start, req.end)
        return ShortestResult(ok=path is not None, path=path)

    result = find_paths(graph, req.start, req.end, MAX_PATHS)
    if result is False:
        return CountResult(ok=False, count=None, paths=None, truncated=False)
    count, paths = result
    return CountResult(ok=True, count=count, paths=paths, truncated=count > len(paths))
