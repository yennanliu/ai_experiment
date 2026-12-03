import pytest
from fastapi.testclient import TestClient

import app as app_module

DEFAULT = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}


@pytest.fixture
def client():
    app_module.reset_graph()
    return TestClient(app_module.app)


def test_get_default_graph(client):
    assert client.get("/graph").json() == DEFAULT


def test_put_replaces_graph(client):
    new = {"X": ["Y"], "Y": []}
    assert client.put("/graph", json=new).status_code == 200
    assert client.get("/graph").json() == new


def test_run_ok(client):
    r = client.post("/run", json={"start": "A"})
    assert r.json() == {"ok": True, "order": ["A", "B", "C", "D"]}


def test_run_cycle(client):
    client.put("/graph", json={"A": ["B"], "B": ["A"]})
    r = client.post("/run", json={"start": "A"})
    assert r.json() == {"ok": False, "order": None}


def test_run_unknown_node(client):
    assert client.post("/run", json={"start": "Z"}).status_code == 404


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Task Runner" in r.text


# ---------- invalid / null input ----------

JSON = {"Content-Type": "application/json"}


@pytest.mark.parametrize("body", ["{not json", "", "null", "[]", '"A"', "1",
                                  '{"A": "B"}', '{"A": null}', '{"A": [1]}', '{"A": [null]}'])
def test_put_rejects_bad_graph(client, body):
    r = client.put("/graph", content=body, headers=JSON)
    assert r.status_code == 422
    assert client.get("/graph").json() == DEFAULT  # graph unchanged


@pytest.mark.parametrize("body", ["{not json", "", "null", "{}", '{"start": null}',
                                  '{"start": 1}', '{"start": ["A"]}', '{"begin": "A"}'])
def test_run_rejects_bad_request(client, body):
    assert client.post("/run", content=body, headers=JSON).status_code == 422


def test_put_empty_graph_then_run_is_404(client):
    assert client.put("/graph", json={}).status_code == 200
    assert client.post("/run", json={"start": "A"}).status_code == 404


# ---------- more graphs through the API ----------

def test_run_next_node_missing_from_graph(client):
    client.put("/graph", json={"A": ["B"]})
    assert client.post("/run", json={"start": "A"}).json() == {"ok": True, "order": ["A", "B"]}


def test_run_ignores_unreachable_cycle(client):
    client.put("/graph", json={"A": [], "X": ["Y"], "Y": ["X"]})
    assert client.post("/run", json={"start": "A"}).json() == {"ok": True, "order": ["A"]}
    assert client.post("/run", json={"start": "X"}).json() == {"ok": False, "order": None}


def test_run_does_not_change_graph(client):
    client.post("/run", json={"start": "A"})
    assert client.get("/graph").json() == DEFAULT


def test_run_uses_latest_graph(client):
    client.put("/graph", json={"A": ["B"], "B": []})
    client.put("/graph", json={"A": ["C"], "C": []})
    assert client.post("/run", json={"start": "A"}).json()["order"] == ["A", "C"]


# ---------- modes ----------

def test_mode_defaults_to_all(client):
    assert client.post("/run", json={"start": "A", "mode": "all"}).json() == \
        client.post("/run", json={"start": "A"}).json()


def test_mode_all_ignores_end(client):
    r = client.post("/run", json={"start": "A", "mode": "all", "end": "C"})
    assert r.json() == {"ok": True, "order": ["A", "B", "C", "D"]}


def test_mode_shortest(client):
    r = client.post("/run", json={"start": "A", "mode": "shortest", "end": "D"})
    assert r.json() == {"ok": True, "path": ["A", "B", "D"]}


def test_mode_shortest_no_path(client):
    r = client.post("/run", json={"start": "D", "mode": "shortest", "end": "A"})
    assert r.json() == {"ok": False, "path": None}


def test_mode_shortest_through_cycle(client):
    client.put("/graph", json={"A": ["B"], "B": ["A", "C"], "C": []})
    r = client.post("/run", json={"start": "A", "mode": "shortest", "end": "C"})
    assert r.json() == {"ok": True, "path": ["A", "B", "C"]}


def test_mode_count(client):
    r = client.post("/run", json={"start": "A", "mode": "count", "end": "D"})
    assert r.json() == {"ok": True, "count": 2, "paths": [["A", "B", "D"], ["A", "C", "D"]], "truncated": False}


def test_mode_count_zero(client):
    r = client.post("/run", json={"start": "D", "mode": "count", "end": "A"})
    assert r.json() == {"ok": True, "count": 0, "paths": [], "truncated": False}


def test_mode_count_cycle(client):
    client.put("/graph", json={"A": ["B"], "B": ["A", "C"], "C": []})
    r = client.post("/run", json={"start": "A", "mode": "count", "end": "C"})
    assert r.json() == {"ok": False, "count": None, "paths": None, "truncated": False}


def test_end_can_be_a_node_only_listed_as_next(client):
    client.put("/graph", json={"A": ["B"]})
    r = client.post("/run", json={"start": "A", "mode": "shortest", "end": "B"})
    assert r.json() == {"ok": True, "path": ["A", "B"]}


@pytest.mark.parametrize("mode", ["shortest", "count"])
def test_unknown_end_is_404(client, mode):
    assert client.post("/run", json={"start": "A", "mode": mode, "end": "Z"}).status_code == 404


@pytest.mark.parametrize("mode", ["shortest", "count"])
def test_unknown_start_is_404(client, mode):
    assert client.post("/run", json={"start": "Z", "mode": mode, "end": "A"}).status_code == 404


@pytest.mark.parametrize("body", [{"start": "A", "mode": "shortest"},
                                  {"start": "A", "mode": "count"},
                                  {"start": "A", "mode": "count", "end": None},
                                  {"start": "A", "mode": "fastest", "end": "D"},
                                  {"start": "A", "mode": None},
                                  {"start": "A", "mode": "shortest", "end": 1}])
def test_bad_mode_request_is_422(client, body):
    assert client.post("/run", json=body).status_code == 422


def test_index_page_has_mode_picker(client):
    html = client.get("/").text
    assert 'id="mode"' in html and 'id="end"' in html


def test_index_page_script_parses():
    """A syntax error in the page script silently breaks the whole UI (V8 via mini-racer, no Node needed)."""
    import json

    from py_mini_racer import MiniRacer

    html = app_module.INDEX.read_text(encoding="utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    MiniRacer().eval(f"new Function({json.dumps(script)})")  # raises on a syntax error


# ---------- count lists paths ----------

def test_count_paths_capped(client):
    g = {}
    for i in range(30):
        g[f"n{i}"] = [f"l{i}", f"r{i}"]
        g[f"l{i}"] = [f"n{i+1}"]
        g[f"r{i}"] = [f"n{i+1}"]
    client.put("/graph", json=g)
    data = client.post("/run", json={"start": "n0", "mode": "count", "end": "n30"}).json()
    assert data["count"] == 2 ** 30
    assert len(data["paths"]) == app_module.MAX_PATHS
    assert data["truncated"] is True


# ---------- random graph ----------

def test_random_graph_default(client):
    r = client.post("/graph/random", json={})
    assert r.status_code == 200
    g = r.json()
    assert len(g) == 8
    assert client.get("/graph").json() == g  # it is saved
    assert client.post("/run", json={"start": "A"}).json()["ok"] is True


def test_random_graph_seeded_is_repeatable(client):
    a = client.post("/graph/random", json={"nodes": 6, "seed": 7}).json()
    b = client.post("/graph/random", json={"nodes": 6, "seed": 7}).json()
    assert a == b and len(a) == 6


def test_random_graph_with_cycle(client):
    client.post("/graph/random", json={"nodes": 6, "seed": 1, "cycle": True})
    assert client.post("/run", json={"start": "A"}).json() == {"ok": False, "order": None}


def test_random_graph_no_body(client):
    assert client.post("/graph/random").status_code == 200


@pytest.mark.parametrize("body", [{"nodes": 0}, {"nodes": 51}, {"density": 2}, {"density": -1},
                                  {"nodes": "x"}, {"cycle": "maybe"}])
def test_random_graph_bad_request(client, body):
    assert client.post("/graph/random", json=body).status_code == 422
    assert client.get("/graph").json() == DEFAULT


def test_index_page_has_random_button(client):
    html = client.get("/").text
    assert 'id="random"' in html and 'id="randomNodes"' in html and 'id="randomCycle"' in html


# ---------- item 2: a task listed only as a next task is a known task ----------

def test_start_can_be_a_node_only_listed_as_next(client):
    client.put("/graph", json={"A": ["B"]})
    assert client.post("/run", json={"start": "B"}).json() == {"ok": True, "order": ["B"]}
    assert client.post("/run", json={"start": "B", "mode": "shortest", "end": "B"}).json() == {"ok": True, "path": ["B"]}
    assert client.post("/run", json={"start": "B", "mode": "count", "end": "B"}).json()["count"] == 1


# ---------- item 4: graph size limit ----------

def test_graph_at_node_limit_is_ok(client):
    n = app_module.MAX_NODES
    g = {f"t{i}": [] for i in range(n)}
    assert client.put("/graph", json=g).status_code == 200


def test_too_many_nodes_is_413(client):
    n = app_module.MAX_NODES
    g = {f"t{i}": [] for i in range(n - 1)}
    g["t0"] = ["x1", "x2"]  # nodes named only in a list count too
    r = client.put("/graph", json=g)
    assert r.status_code == 413 and "nodes" in r.json()["detail"]
    assert client.get("/graph").json() == DEFAULT


def test_too_many_edges_is_413(client):
    g = {"A": ["B"] * (app_module.MAX_EDGES + 1), "B": []}
    r = client.put("/graph", json=g)
    assert r.status_code == 413 and "edges" in r.json()["detail"]
    assert client.get("/graph").json() == DEFAULT


# ---------- item 5: count mode does the work once ----------

def test_run_does_not_recheck_the_graph(client, monkeypatch):
    """The graph is checked once when saved, not on every run."""
    import runner
    calls = []
    real = runner._validate
    monkeypatch.setattr(runner, "_validate", lambda *a: calls.append(a) or real(*a))
    for body in [{"start": "A"}, {"start": "A", "mode": "shortest", "end": "D"},
                 {"start": "A", "mode": "count", "end": "D"}]:
        assert client.post("/run", json=body).status_code == 200
    assert calls == []
    client.put("/graph", json={"A": []})
    assert len(calls) == 1


def test_count_with_dead_ends_is_fast(client):
    import time
    g = {"S": ["n0", "END"], "END": []}
    for i in range(25):
        g[f"n{i}"] = [f"l{i}", f"r{i}"]
        g[f"l{i}"] = [f"n{i+1}"]
        g[f"r{i}"] = [f"n{i+1}"]
    client.put("/graph", json=g)
    t = time.perf_counter()
    r = client.post("/run", json={"start": "S", "mode": "count", "end": "END"}).json()
    assert r == {"ok": True, "count": 1, "paths": [["S", "END"]], "truncated": False}
    assert time.perf_counter() - t < 1


# ---------- item 6: typed responses in the API schema ----------

def test_openapi_describes_responses(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    for name in ["RunAllResult", "ShortestResult", "CountResult", "RunRequest", "RandomRequest"]:
        assert name in schemas, name
    run_schema = str(spec["paths"]["/run"]["post"]["responses"]["200"])
    for name in ["RunAllResult", "ShortestResult", "CountResult"]:
        assert name in run_schema
    assert set(schemas["CountResult"]["properties"]) == {"ok", "count", "paths", "truncated"}


# ---------- item 9: page details ----------

def test_page_has_favicon(client):
    assert 'rel="icon"' in client.get("/").text


def test_page_suggests_task_names(client):
    html = client.get("/").text
    assert '<datalist id="tasks">' in html
    assert 'list="tasks"' in html.split('id="start"')[1].split(">")[0] or 'list="tasks"' in html.split('id="start"')[0].rsplit("<", 1)[1]
    assert 'list="tasks"' in html.split('id="end"')[0].rsplit("<", 1)[1] + html.split('id="end"')[1].split(">")[0]


def test_page_asks_before_replacing_graph(client):
    html = client.get("/").text
    handler = html.split('$("random").onclick')[1].split("};")[0]
    assert "confirm(" in handler


# ---------- the graph is injected as a read-only snapshot ----------

def test_graph_can_be_injected(client):
    from runner import TaskGraph
    app_module.app.dependency_overrides[app_module.current_graph] = lambda: TaskGraph({"X": ["Y"]})
    try:
        assert client.post("/run", json={"start": "X"}).json() == {"ok": True, "order": ["X", "Y"]}
        assert client.get("/graph").json() == {"X": ["Y"]}
    finally:
        app_module.app.dependency_overrides.clear()
    assert client.get("/graph").json() == DEFAULT


def test_save_swaps_in_a_new_snapshot(client):
    before = app_module.current_graph()
    client.put("/graph", json={"X": ["Y"]})
    assert before.to_dict() == DEFAULT  # a run holding the old snapshot is unaffected
    assert app_module.current_graph().to_dict() == {"X": ["Y"]}
    assert app_module.current_graph() is not before


def test_runs_during_saves_always_see_a_whole_graph():
    """Threads saving and running at once: every result belongs to one of the two graphs.

    (The old design, one dict that saves cleared and refilled, failed this with
    KeyErrors and false "cycle" answers.)
    """
    import sys
    import threading

    from models import RunRequest

    app_module.reset_graph()
    g1 = {f"a{i}": [f"a{i+1}"] for i in range(200)}
    g2 = {f"a{i}": [] for i in range(200)}
    ok1 = [f"a{i}" for i in range(201)]
    errors, results = [], []

    def saver():
        for i in range(300):
            app_module.put_graph(g1 if i % 2 else g2)

    def runner_thread():
        try:
            for _ in range(300):
                res = app_module.run_task(RunRequest(start="a0"), app_module.current_graph())
                results.append(res.order)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    app_module.put_graph(g1)
    threads = [threading.Thread(target=saver)] + [threading.Thread(target=runner_thread) for _ in range(3)]
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads very often to expose races
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old_interval)
    assert errors == []
    assert all(order in (ok1, ["a0"]) for order in results)
