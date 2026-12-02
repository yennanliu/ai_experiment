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
    assert r.json() == {"ok": True, "count": 2, "paths": [["A", "B", "D"], ["A", "C", "D"]]}


def test_mode_count_zero(client):
    r = client.post("/run", json={"start": "D", "mode": "count", "end": "A"})
    assert r.json() == {"ok": True, "count": 0, "paths": []}


def test_mode_count_cycle(client):
    client.put("/graph", json={"A": ["B"], "B": ["A", "C"], "C": []})
    r = client.post("/run", json={"start": "A", "mode": "count", "end": "C"})
    assert r.json() == {"ok": False, "count": None, "paths": None}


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
    """A syntax error in the page script silently breaks the whole UI."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    html = (app_module.INDEX).read_text(encoding="utf-8")
    script = html.split("<script>")[1].split("</script>")[0]
    r = subprocess.run([node, "-e", "new Function(require('fs').readFileSync(0, 'utf8'))"],
                       input=script, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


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
