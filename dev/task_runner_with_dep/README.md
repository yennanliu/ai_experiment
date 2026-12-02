# Task Runner with Dependencies

A small POC: give it a start task, and it runs that task plus everything it depends on, dependencies first. If the dependencies form a cycle, it returns `false` (the task cannot be completed).

See [`doc/spec.md`](doc/spec.md) for the spec and [`doc/plan.md`](doc/plan.md) for the implementation plan.

## Requirements
- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

## Setup
```bash
uv sync
```

## Run the app
```bash
uv run uvicorn app:app --reload
```
Open http://127.0.0.1:8000. On the page you can:
- see the current tasks and their dependencies;
- edit the graph as JSON and click **Save**;
- enter a start task and click **Run** to see the order the tasks ran in, or "Cycle detected".

The graph is kept in memory and resets to the default when the server restarts.

## Graph format
Each task maps to the list of tasks it depends on:
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
Running `A` gives `D → B → C → A`.

## API
| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/graph` | none | the current graph |
| `PUT` | `/graph` | the graph JSON | the saved graph, or `422` if it is malformed |
| `POST` | `/run` | `{"start": "A"}` | `{"ok": true, "order": [...]}`, or `{"ok": false, "order": null}` on a cycle; `404` for an unknown start task; `422` for a malformed request |

Example:
```bash
curl -X POST http://127.0.0.1:8000/run -H 'Content-Type: application/json' -d '{"start": "A"}'
```

## Run the tests
```bash
uv run pytest            # all tests
uv run pytest -v         # list each test
uv run pytest tests/test_runner.py   # core logic only
```
- `tests/test_runner.py`: the core logic. It covers graph shapes, multiple paths, cycles, large graphs, random graphs checked against Python's `graphlib`, and invalid input.
- `tests/test_api.py`: the HTTP API, including invalid JSON and `null` input.

## Project layout
```
runner.py           core logic: run(graph, start) -> order | False
app.py              FastAPI app
static/index.html   the web page
tests/              unit tests
doc/                spec and plan
```
