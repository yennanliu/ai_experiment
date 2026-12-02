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
