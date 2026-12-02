# Task Runner with Dependencies — POC Spec

## Goal
Given a start node, run it and every task it depends on, in dependency order. Target: working in 30 minutes; iterate later.

## Scope
- **In:** in-memory graph, a small API, one web page.
- **Out:** database, auth, deployment, parallelism, scaling, race conditions, retries.
- Graphs have fewer than 10 nodes. Assume valid input (happy path).

## Data Model
The graph maps each node to the nodes it depends on:
```json
{"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
```
"Running" a task only records it as executed.

## Behavior
Input: one start node, e.g. `A`.
1. Walk every node reachable from `A` through its dependencies.
2. Detect cycles with DFS.
3. If a cycle exists, return `false`: the task cannot be completed.
4. Otherwise, run the nodes in topological order (dependencies first) and return the executed order.

Examples:
- Start `A` on the graph above → `["D", "B", "C", "A"]`
- `{"A": ["B"], "B": ["A"]}` → `false`

## API
- `GET /graph`: return the current graph.
- `PUT /graph`: replace the graph (JSON body).
- `POST /run` with `{"start": "A"}`:
  - success → `{"ok": true, "order": ["D", "B", "C", "A"]}`
  - cycle → `{"ok": false, "order": null}`

## UI
One static HTML page that:
- lists the current nodes and their dependencies;
- lets the user edit the graph as JSON and save it;
- takes a start node and has a **Run** button;
- shows the executed order, or "Cycle detected: cannot complete."

## Stack
Python + FastAPI: one `app.py` and one `index.html`. Run with `uv run uvicorn app:app --reload`.

## Done When
- The acyclic example returns the correct order.
- The cyclic example returns `false`.
- The UI shows both results.
