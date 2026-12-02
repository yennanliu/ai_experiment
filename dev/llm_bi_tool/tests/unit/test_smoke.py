from fastapi.testclient import TestClient

from llm_bi.main import create_app
from llm_bi.settings import Settings
from tests.contract_helpers import validate_against


def test_health_ok_and_matches_contract(tmp_path):
    client = TestClient(create_app(Settings(static_dir=tmp_path)))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    validate_against("health", response.json())


def test_serves_static_index_when_present(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>LLM BI</title>")
    client = TestClient(create_app(Settings(static_dir=tmp_path)))
    response = client.get("/")
    assert response.status_code == 200
    assert "LLM BI" in response.text


def test_api_routes_win_over_static(tmp_path):
    (tmp_path / "index.html").write_text("index")
    client = TestClient(create_app(Settings(static_dir=tmp_path)))
    assert client.get("/api/health").json()["status"] == "ok"


def test_starts_without_static_dir(tmp_path):
    client = TestClient(create_app(Settings(static_dir=tmp_path / "missing")))
    assert client.get("/api/health").status_code == 200


def test_app_factory_reads_env(monkeypatch, tmp_path):
    from llm_bi.main import app_factory

    monkeypatch.setenv("STATIC_DIR", str(tmp_path))
    app = app_factory()
    assert app.state.settings.static_dir == tmp_path
