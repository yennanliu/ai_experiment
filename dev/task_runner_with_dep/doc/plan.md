# Implementation Plan (TDD)

Rule for every phase: write the test first, watch it fail, implement, then run the full suite. A phase is done only when all tests pass.

## Phase 0: Setup
- `uv` project with `fastapi`, `uvicorn`, and dev deps `pytest`, `httpx`.
- **Validate:** `uv run pytest` runs (0 tests is fine).

## Phase 1: Core runner (`runner.py`)
`run(graph, start) -> list[str] | False`

Tests first (`tests/test_runner.py`):
- single node with no deps → `["A"]`
- chain `A→B→C` → `["C", "B", "A"]`
- diamond `A→B,C; B,C→D` → `["D", "B", "C", "A"]`, each node once
- only nodes reachable from start run
- self-loop `A→A` → `False`
- 2-node cycle `A→B→A` → `False`
- cycle below start `A→B→C→B` → `False`
- a dependency missing from the graph counts as a leaf

**Validate:** all runner tests pass.

## Phase 2: API (`app.py`)
Tests first (`tests/test_api.py`, FastAPI `TestClient`):
- `GET /graph` returns the default graph
- `PUT /graph` replaces it; `GET` returns the new one
- `POST /run {"start": "A"}` → `{"ok": true, "order": [...]}`
- `POST /run` on a cyclic graph → `{"ok": false, "order": null}`
- unknown start node → 404
- `GET /` serves the HTML page

**Validate:** all tests pass.

## Phase 3: UI (`static/index.html`)
Plain HTML + `fetch`, no build step: graph list, JSON editor + Save, start input + Run, result line.

**Validate:** `uv run uvicorn app:app --reload`, open `http://127.0.0.1:8000`, run the default graph (sees order), save a cyclic graph and run it (sees "Cycle detected").

## Later (not now)
Real task commands, run status per node, graph visualization, parallel runs.
