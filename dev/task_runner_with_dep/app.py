from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, model_validator

from graphgen import random_graph
from runner import count_paths, list_paths, run, shortest_path

DEFAULT_GRAPH = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_PATHS = 100  # count mode lists at most this many paths

app = FastAPI(title="Task Runner")
graph: dict[str, list[str]] = {}


def reset_graph() -> None:
    graph.clear()
    graph.update({k: list(v) for k, v in DEFAULT_GRAPH.items()})


reset_graph()


class RunRequest(BaseModel):
    start: str
    mode: Literal["all", "shortest", "count"] = "all"
    end: str | None = None

    @model_validator(mode="after")
    def end_needed(self):
        if self.mode != "all" and self.end is None:
            raise ValueError(f"mode '{self.mode}' needs an end node")
        return self


class RandomRequest(BaseModel):
    nodes: int = Field(8, ge=1, le=50)
    density: float = Field(0.3, ge=0, le=1)
    seed: int | None = None
    cycle: bool = False


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX.read_text(encoding="utf-8")


@app.get("/graph")
def get_graph() -> dict[str, list[str]]:
    return graph


@app.put("/graph")
def put_graph(new: dict[str, list[str]]) -> dict[str, list[str]]:
    graph.clear()
    graph.update(new)
    return graph


@app.post("/run")
def run_task(req: RunRequest) -> dict:
    if req.start not in graph:
        raise HTTPException(404, f"unknown node: {req.start}")
    if req.mode == "all":
        order = run(graph, req.start)
        return {"ok": order is not False, "order": order or None}

    known = set(graph).union(*graph.values())
    if req.end not in known:
        raise HTTPException(404, f"unknown node: {req.end}")
    if req.mode == "shortest":
        path = shortest_path(graph, req.start, req.end)
        return {"ok": path is not None, "path": path}
    count = count_paths(graph, req.start, req.end)
    if count is False:
        return {"ok": False, "count": None, "paths": None}
    return {"ok": True, "count": count, "paths": list_paths(graph, req.start, req.end, MAX_PATHS)}


@app.post("/graph/random")
def put_random_graph(req: RandomRequest | None = None) -> dict[str, list[str]]:
    req = req or RandomRequest()
    return put_graph(random_graph(req.nodes, req.density, req.seed, req.cycle))
