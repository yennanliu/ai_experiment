# Task Runner with Dependencies — Spec

## Current stage
**Working POC**: one process, in-memory graph, no users. Everything under "Built" works and is covered by unit tests (`uv run pytest`) and an end-to-end script (`uv run python scripts/e2e.py`). Next: fix the known issues, then pick items from the roadmap.

## Data model
A graph maps each task to the tasks that run after it. `"A": ["B"]` means A runs first, then B. A task that appears only in another task's list has no tasks after it.
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
"Running" a task only records it in the result; no real work is done.

## Built
### Modes (`POST /run`)
| Mode | Input | Result on the graph above | If a cycle is reachable from start |
|---|---|---|---|
| `all` (default) | start | run order, start first: `A, B, C, D`. A task runs once every task pointing to it has run. | `false` |
| `shortest` | start, end | the path with the fewest steps: `A, B, D`. `null` if there is none. | still works |
| `count` | start, end | the number of routes (`2`) plus the first 100 routes | `false` |

### API
- `GET /graph`, `PUT /graph`: read or replace the in-memory graph (`422` if malformed).
- `POST /run`: see Modes. Returns `404` for an unknown start or end, and `422` for a malformed request.
- `POST /graph/random`: generate and save a random graph (`nodes` 1–50, `density`, `seed`, `cycle`).

### UI (`static/index.html`)
Lists the tasks, edits and saves the graph as JSON, generates random graphs, runs any mode, and shows the result, including every listed route for `count`.

### Tooling
- `graphgen.py`: random graph generator, also usable from the command line.
- `examples.json`: 12 graphs with hand-checked results for every mode.
- `scripts/e2e.py`: starts the app and checks the examples, random graphs and error cases over HTTP, against checkers that share no code with the app. `-v` prints every input graph and output.

## Known issues (fix next)
1. `count` can take a very long time when there are many dead-end routes, because listing routes explores all of them.
2. `all` rejects a start task that appears only in another task's list, while `shortest` and `count` accept such a task as an end.
3. The graph is one global dict. It is not safe if a run and a save happen at the same time, and it is not shared between server processes.
4. `PUT /graph` has no size limit.

## Roadmap (not built)
| Item | Notes |
|---|---|
| Restructure the code | Split into `models` (Pydantic request and response types), `service` (the graph algorithms, today's `runner.py`), `store` (a graph storage interface) and `api` (the routes). The later items plug into the store or the service. |
| Save and load graphs in a DB | A `GraphStore` interface with an in-memory version (today's behavior) and a DB version (SQLite first, then Postgres). Each graph gets an id and a name. |
| Run history | Store each run: graph id and version, mode, input, result and time. Add `GET /runs` to list them. Needs the DB. |
| User login, accounts, auth | Accounts with token- or session-based auth; each graph and run has an owner. Needs the DB. |
| Multiple users on one graph | Version each graph, and reject a save based on an old version, so two saves can't silently overwrite each other. Each run reads one fixed version. |
| Graphs too big for one machine | Keep edges in the DB and read them as needed instead of loading the whole graph, or use a graph database or a batch job (e.g. Spark). Only worth it with a real use case. |
| Deploy to a cloud (e.g. AWS) | A container image on App Runner or ECS Fargate, with RDS Postgres; settings from environment variables; health check, logs and metrics. Needs the DB first, because in-memory state is lost on restart and isn't shared between servers. |
| Real tasks | Run a command per task, with status, logs, retries, and independent tasks running in parallel. |
