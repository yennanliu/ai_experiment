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
    assert r.json() == {"ok": True, "order": ["D", "B", "C", "A"]}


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

def test_run_dependency_missing_from_graph(client):
    client.put("/graph", json={"A": ["B"]})
    assert client.post("/run", json={"start": "A"}).json() == {"ok": True, "order": ["B", "A"]}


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
    assert client.post("/run", json={"start": "A"}).json()["order"] == ["C", "A"]
