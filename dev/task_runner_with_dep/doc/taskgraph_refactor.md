# From a shared dict to `TaskGraph` snapshots

## Summary
The app used to keep the graph in one global dict. Every request passed that dict to plain functions in `runner.py`, and saving cleared and refilled it in place. We replaced it with `TaskGraph`, a class that checks and copies a graph once and can't be changed afterwards. The app holds one current `TaskGraph`, routes receive it through FastAPI's `Depends`, and saving swaps in a new one.

The result: requests no longer repeat work, runs and saves can safely happen at the same time, and the graph source can be replaced (in tests now, by a database later) without touching the routes.

## The problem
Passing the dict to functions was not the problem in itself. Python passes a reference, so nothing was copied. The cost was in two other places.

**1. Every request repeated work that only changes on save.**
Each `/run` re-checked the whole graph (every task name and every edge) and rebuilt the set of known tasks. Both walk the entire graph, on every request, even though the graph only changes when someone saves.

**2. A run and a save at the same time could produce wrong answers.**
Saving did this to the dict that running requests were reading:
```python
graph.clear()       # a running request now sees an empty graph...
graph.update(new)   # ...then the new graph, possibly halfway through its own work
```
FastAPI runs these routes in a thread pool, so this really happens under load. A run could start on the old graph and finish on the new one. In our tests the old design:
- crashed with `KeyError` (80 times in a thread test), returned as HTTP 500;
- reported a cycle that doesn't exist (123 wrong answers in the same test);
- over real HTTP, returned 32 to 44 wrong answers out of 900 runs whenever saves happened at the same time.

These are the worst kind of bug: rare, timing-dependent, and silent. The answer looks normal but is wrong.

## What changed
**Before**
```python
graph = {}                                    # one global, changed in place

@app.post("/run")
def run_task(req):
    order = run(graph, req.start)             # re-checks the whole graph every time
```
**After**
```python
_current = TaskGraph(DEFAULT_GRAPH)           # checked once, read-only

def current_graph() -> TaskGraph:
    return _current

@app.put("/graph")
def put_graph(new):
    global _current
    _current = TaskGraph(new)                 # build a new one, swap it in

@app.post("/run")
def run_task(req, g: TaskGraph = Depends(current_graph)):
    order = g.run(req.start)                  # no re-checking
```

`TaskGraph` in `runner.py`:
- **Checks once:** it checks the graph when it's built. Methods only check the task names they're given, which is cheap.
- **Copies once:** it keeps its own copy, so later changes to the caller's dict can't affect it.
- **Works things out once:** the set of tasks (including tasks only named in a list) and the edge count.
- **Is read-only:** setting an attribute raises an error. To change the graph, build a new `TaskGraph`.
- **Provides the algorithms as methods:** `run`, `shortest_path` and `find_paths`.

The old functions still exist as one-line shortcuts (`run(graph, start)` is `TaskGraph(graph).run(start)`), so existing code and tests keep working.

## Why the swap is safe
Replacing `_current` is one assignment. A request that has already received a `TaskGraph` keeps that object until it finishes, and nothing can change it. A request either sees the whole old graph or the whole new one, never a mix. No locks are needed.

## Side by side
| | Before | After |
|---|---|---|
| Graph check | on every request | once, on save |
| Set of known tasks | rebuilt on every request | worked out once, on save |
| Saving during a run | the run can see a half-saved graph | the run keeps its own snapshot |
| Changing the graph | anyone holding the dict can change it | impossible; build a new one |
| Replacing the graph source | edit the routes | override `current_graph` (tests already do this) |

## Benefits
- **Correct under load.** Concurrent runs and saves always give answers from one whole graph.
- **Less work per request.** The costly checks happen once per save, not once per run.
- **Easier to test.** Tests can inject any graph with `app.dependency_overrides`.
- **Ready for storage.** A database-backed store only needs to supply a `TaskGraph` through `current_graph()`; the routes and algorithms stay the same.

## Trade-offs
- **Saving copies the graph.** That's a one-time cost per save, capped by the size limit (1,000 tasks, 10,000 edges).
- **Old snapshots stay in memory briefly.** A run that started before a save keeps the old graph alive until it finishes; then it's freed.
- **Still one process.** The graph lives in one server process's memory. It isn't shared between processes and is lost on restart. That needs the storage item on the roadmap.

## How it's tested
- `tests/test_taskgraph.py`: the graph is checked once for many calls, `TaskGraph` copies its input and is read-only, and the methods match the shortcut functions.
- `tests/test_api.py`: runs don't re-check the graph, a test can inject a graph, saving swaps in a new snapshot, and a thread test runs while saving.
- `tests/test_concurrency.py`: real concurrent HTTP requests against a server process, covering many runs on one graph, runs during saves, reads during saves, random generation during runs, and bad requests mixed with good ones. Run against the old version (commit `cb4d120`) with `TASK_RUNNER_URL`, the runs-during-saves test failed 3 times out of 3. Against the current version all 6 tests passed 5 times out of 5.
