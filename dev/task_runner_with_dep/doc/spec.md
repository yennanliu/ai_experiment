# Task Runner with Dependencies — POC Spec

## Goal
Given a start node, run it first, then every task after it, in order. Target: working in 30 minutes; iterate later.

## Scope
- **In:** in-memory graph, a small API, one web page.
- **Out:** database, auth, deployment, parallelism, scaling, race conditions, retries.
- Graphs have fewer than 10 nodes. Assume valid input (happy path).

## Data Model
The graph maps each node to the nodes that run after it (`"A": ["B"]` means A, then B):
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
"Running" a task only records it as executed.

## Behavior
Input: one start node, e.g. `A`.
1. Collect every node reachable from `A`.
2. Order them with Kahn's algorithm: a node runs once every node pointing to it has run.
3. If some nodes never become ready, there is a cycle: return `false`.
4. Otherwise, return the run order, start first.

Examples:
- Start `A` on the graph above → `["A", "B", "C", "D"]`
- `{"A": ["B"], "B": ["A"]}` → `false`

## Modes (added after the POC)
- `all` (default): the behavior above.
- `shortest`: fewest-steps path from start to end, or `null`.
- `count`: number of routes from start to end, or `false` on a reachable cycle.

## API
- `GET /graph`: return the current graph.
- `PUT /graph`: replace the graph (JSON body).
- `POST /run` with `{"start": "A"}`:
  - success → `{"ok": true, "order": ["A", "B", "C", "D"]}`
  - cycle → `{"ok": false, "order": null}`

## UI
One static HTML page that:
- lists the current nodes and the nodes after each;
- lets the user edit the graph as JSON and save it;
- takes a start node and has a **Run** button;
- shows the executed order, or "Cycle detected: cannot complete."

## Stack
Python + FastAPI: one `app.py` and one `index.html`. Run with `uv run uvicorn app:app --reload`.

## Done When
- The acyclic example returns the correct order.
- The cyclic example returns `false`.
- The UI shows both results.
