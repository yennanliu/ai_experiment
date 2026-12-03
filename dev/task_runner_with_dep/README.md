# Task Runner with Dependencies

A small POC: give it a start task, and it runs that task first, then every task after it, in order. If those tasks form a cycle, it returns `false` (the task cannot be completed).

See [`doc/spec.md`](doc/spec.md) for the spec, [`doc/plan.md`](doc/plan.md) for the implementation plan, and [`doc/taskgraph_refactor.md`](doc/taskgraph_refactor.md) for why the graph is a read-only `TaskGraph`.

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
- generate a random graph (choose the node count, tick **with cycle** to add one);
- pick a mode, enter the start task (and end task), and click **Run**.

The graph is kept in memory and resets to the default when the server restarts.

## Graph format
Each task maps to the list of tasks that run after it. `"A": ["B"]` means A runs first, then B. A task runs only after every task pointing to it has run:
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
Running `A` gives `A → B → C → D` (D waits for both B and C).

## Modes
| Mode | Input | Result on `{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}` |
|---|---|---|
| **Run all** (`all`, default) | start | start `A` → `A → B → C → D`; `false` if a cycle is reachable |
| **Shortest path** (`shortest`) | start, end | `A` to `D` → `A → B → D` (fewest steps; ties follow list order); no path → `null`. Works through cycles. |
| **Count paths** (`count`) | start, end | `A` to `D` → `2`, listing each route: `A → B → D`, `A → C → D` (first 100 listed); no path → `0`; `false` if a cycle is reachable from the start |

## Example graphs
Copy a graph into the editor, click **Save**, then try each mode with the start and end shown.
All 12 live in [`examples.json`](examples.json). `tests/test_examples.py` and `scripts/e2e.py` check every mode of every example.

**1. Single task** (start `A`, end `A`)
```json
{"A": []}
```
- run all: A
- shortest: A
- count: 1: A

**2. Chain** (start `A`, end `D`)
```json
{"A": ["B"], "B": ["C"], "C": ["D"], "D": []}
```
- run all: A → B → C → D
- shortest: A → B → C → D
- count: 1: A → B → C → D

**3. Diamond (D waits for both B and C)** (start `A`, end `D`)
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
- run all: A → B → C → D
- shortest: A → B → D
- count: 2: A → B → D; A → C → D

**4. Fan-out** (start `A`, end `D`)
```json
{"A": ["B", "C", "D"], "B": [], "C": [], "D": []}
```
- run all: A → B → C → D
- shortest: A → D
- count: 1: A → D

**5. Build pipeline** (start `checkout`, end `deploy`)
```json
{"checkout": ["install"], "install": ["lint", "test"], "lint": ["build"], "test": ["build"], "build": ["deploy"], "deploy": []}
```
- run all: checkout → install → lint → test → build → deploy
- shortest: checkout → install → lint → build → deploy
- count: 2: checkout → install → lint → build → deploy; checkout → install → test → build → deploy

**6. Short and long path to the same task (E waits for D)** (start `A`, end `E`)
```json
{"A": ["B", "E"], "B": ["C"], "C": ["D"], "D": ["E"], "E": []}
```
- run all: A → B → C → D → E
- shortest: A → E
- count: 2: A → B → C → D → E; A → E

**7. Start in the middle (X and A do not run)** (start `B`, end `D`)
```json
{"X": ["A"], "A": ["B"], "B": ["C", "D"], "C": [], "D": []}
```
- run all: B → C → D
- shortest: B → D
- count: 1: B → D

**8. Cycle that the start cannot reach is ignored** (start `A`, end `B`)
```json
{"A": ["B"], "B": [], "X": ["Y"], "Y": ["X"]}
```
- run all: A → B
- shortest: A → B
- count: 1: A → B

**9. Self-loop: cannot complete (shortest path still works)** (start `A`, end `B`)
```json
{"A": ["B"], "B": ["B"]}
```
- run all: cycle, cannot complete
- shortest: A → B
- count: cycle, cannot count

**10. Three-task cycle: cannot complete (shortest path still works)** (start `A`, end `C`)
```json
{"A": ["B"], "B": ["C"], "C": ["A"]}
```
- run all: cycle, cannot complete
- shortest: A → B → C
- count: cycle, cannot count

**11. 3x3 grid, each task goes right and down** (start `A`, end `I`)
```json
{"A": ["B", "D"], "B": ["C", "E"], "C": ["F"], "D": ["E", "G"], "E": ["F", "H"], "F": ["I"], "G": ["H"], "H": ["I"], "I": []}
```
- run all: A → B → D → C → E → G → F → H → I
- shortest: A → B → C → F → I
- count: 6: A → B → C → F → I; A → B → E → F → I; A → B → E → H → I; A → D → E → F → I; A → D → E → H → I; A → D → G → H → I

**12. No route: the end comes before the start** (start `C`, end `A`)
```json
{"A": ["B"], "B": ["C"], "C": []}
```
- run all: C
- shortest: no path
- count: 0

## API
| Method | Path | Body | Response |
|---|---|---|---|
| `GET` | `/graph` | none | the current graph |
| `PUT` | `/graph` | the graph JSON | the saved graph; `422` if it is malformed; `413` above 1,000 tasks or 10,000 edges |
| `POST` | `/run` | `{"start": "A"}` or `{"start": "A", "mode": "all"}` | `{"ok": true, "order": [...]}`, or `{"ok": false, "order": null}` on a cycle |
| `POST` | `/run` | `{"start": "A", "mode": "shortest", "end": "D"}` | `{"ok": true, "path": [...]}`, or `{"ok": false, "path": null}` if there is no path |
| `POST` | `/run` | `{"start": "A", "mode": "count", "end": "D"}` | `{"ok": true, "count": 2, "paths": [["A","B","D"], ["A","C","D"]], "truncated": false}` (at most 100 paths; `truncated` is true when there are more), or `{"ok": false, "count": null, "paths": null, "truncated": false}` on a cycle |
| `POST` | `/graph/random` | `{"nodes": 8, "density": 0.3, "seed": 1, "cycle": false}` (all optional) | the new random graph, which is also saved; `422` if `nodes` is not 1–50 or `density` not 0–1 |

Any task in the graph can be a start or end, including one that appears only in another task's list. Full request and response schemas are at `/docs`. `/run` returns `404` for an unknown start or end task, and `422` for a malformed request (bad JSON, unknown mode, or `shortest`/`count` without `end`).

Example:
```bash
curl -X POST http://127.0.0.1:8000/run -H 'Content-Type: application/json' -d '{"start": "A"}'
```

## Random graphs
`graphgen.py` makes random graphs for testing. Every task is reachable from `A`. Without `--cycle` there is no cycle; with it there is always one reachable from `A`.
```bash
uv run python graphgen.py --nodes 10 --density 0.3 --seed 1          # prints JSON
uv run python graphgen.py --nodes 10 --seed 1 --cycle
```
The same generator is on the page (**Generate**) and in the API (`POST /graph/random`).

## Run the tests
```bash
uv run pytest            # all tests
uv run pytest -v         # list each test
uv run pytest tests/test_runner.py   # core logic only
```
- `tests/test_runner.py`: the core logic for all three modes. It covers graph shapes, multiple paths, cycles, large graphs, random graphs checked against Python's `graphlib` and against brute-force path listing, and invalid input.
- `tests/test_api.py`: the HTTP API, including invalid JSON and `null` input.
- `tests/test_examples.py`: every example above gives its stated result in every mode.
- `tests/test_taskgraph.py`: `TaskGraph` checks and copies the graph once, is read-only, and matches the shortcut functions.
- `tests/test_concurrency.py`: real concurrent HTTP requests against a server process (runs during saves always see one whole graph). Set `TASK_RUNNER_URL` to test a server that's already running.
- `tests/test_directions.py`: every mode for every ordered pair of tasks (both directions) on many graphs, including tasks only listed, plus a check that reversing the graph mirrors the routes.
- `tests/test_graphgen.py`: the random graph generator.
- `tests/test_e2e_script.py`: a short run of the e2e script below.

## End-to-end test
`scripts/e2e.py` starts the real app on a free port and drives it over HTTP. It checks every example in every mode. It then checks random graphs (a third with a cycle) in every mode, against independent checkers that share no code with `runner.py`: Python's `graphlib` and brute-force route listing. Last, it checks error responses and the page.
```bash
uv run python scripts/e2e.py                 # ~1s, exit code 0 on success
uv run python scripts/e2e.py --rounds 300 --seed 7
uv run python scripts/e2e.py --url http://127.0.0.1:8000   # test a running app (overwrites its graph)
uv run python scripts/e2e.py -v --rounds 2   # print every input graph (JSON) and every output
```
On a failure it always prints the graph, the request and the response that failed.

## Project layout
```
runner.py           core logic: TaskGraph (checked once, read-only; run, shortest_path, find_paths)
                    plus one-off shortcut functions run(graph, start), ...
models.py           API request and response models
oracles.py          independent checkers shared by the tests and the e2e script
graphgen.py         random graph generator (also a CLI)
app.py              FastAPI app
static/index.html   the web page
examples.json       example graphs with expected results for every mode
scripts/e2e.py      end-to-end test against the real app
tests/              unit tests
doc/                spec and plan
```
