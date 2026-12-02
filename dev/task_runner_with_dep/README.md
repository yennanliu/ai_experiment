# Task Runner with Dependencies

A small POC: give it a start task, and it runs that task first, then every task after it, in order. If those tasks form a cycle, it returns `false` (the task cannot be completed).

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
- see the current tasks and the tasks after each one;
- edit the graph as JSON and click **Save**;
- enter a start task and click **Run** to see the order the tasks ran in, or "Cycle detected".

The graph is kept in memory and resets to the default when the server restarts.

## Graph format
Each task maps to the list of tasks that run after it. `"A": ["B"]` means A runs first, then B. A task runs only after every task pointing to it has run:
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
Running `A` gives `A → B → C → D` (D waits for both B and C).

## Example graphs
Copy a graph into the editor, click **Save**, enter the start task, and click **Run**.
All 10 live in [`examples.json`](examples.json), and `tests/test_examples.py` checks each one gives the result shown.

**1. Single task** — start `A` → A
```json
{"A": []}
```

**2. Chain** — start `A` → A → B → C → D
```json
{"A": ["B"], "B": ["C"], "C": ["D"], "D": []}
```

**3. Diamond (D waits for both B and C)** — start `A` → A → B → C → D
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```

**4. Fan-out** — start `A` → A → B → C → D
```json
{"A": ["B", "C", "D"], "B": [], "C": [], "D": []}
```

**5. Build pipeline** — start `checkout` → checkout → install → lint → test → build → deploy
```json
{"checkout": ["install"], "install": ["lint", "test"], "lint": ["build"], "test": ["build"], "build": ["deploy"], "deploy": []}
```

**6. Short and long path to the same task (E waits for D)** — start `A` → A → B → C → D → E
```json
{"A": ["B", "E"], "B": ["C"], "C": ["D"], "D": ["E"], "E": []}
```

**7. Start in the middle (X and A do not run)** — start `B` → B → C → D
```json
{"X": ["A"], "A": ["B"], "B": ["C", "D"], "C": [], "D": []}
```

**8. Cycle that the start cannot reach is ignored** — start `A` → A → B
```json
{"A": ["B"], "B": [], "X": ["Y"], "Y": ["X"]}
```

**9. Self-loop: cannot complete** — start `A` → Cycle detected: cannot complete
```json
{"A": ["B"], "B": ["B"]}
```

**10. Three-task cycle: cannot complete** — start `A` → Cycle detected: cannot complete
```json
{"A": ["B"], "B": ["C"], "C": ["A"]}
```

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
- `tests/test_examples.py`: the 10 example graphs above give their stated results.

## Project layout
```
runner.py           core logic: run(graph, start) -> order | False
app.py              FastAPI app
static/index.html   the web page
examples.json       10 example graphs with expected results
tests/              unit tests
doc/                spec and plan
```
