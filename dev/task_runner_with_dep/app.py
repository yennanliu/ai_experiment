from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from runner import run

DEFAULT_GRAPH = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
INDEX = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Task Runner")
graph: dict[str, list[str]] = {}


def reset_graph() -> None:
    graph.clear()
    graph.update({k: list(v) for k, v in DEFAULT_GRAPH.items()})


reset_graph()


class RunRequest(BaseModel):
    start: str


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
    order = run(graph, req.start)
    return {"ok": order is not False, "order": order or None}
