import sqlite3
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def build_fixture_db(path: Path) -> Path:
    """Build the fixture DB from readable SQL (never committed as a binary)."""
    conn = sqlite3.connect(path)
    conn.executescript((FIXTURES / "build.sql").read_text(encoding="utf-8"))
    conn.commit()
    conn.close()
    return path


@pytest.fixture(scope="session")
def fixture_db_path(tmp_path_factory) -> Path:
    return build_fixture_db(tmp_path_factory.mktemp("fixture") / "data.db")


@pytest.fixture
def fixture_db(fixture_db_path):
    conn = sqlite3.connect(f"file:{fixture_db_path}?mode=ro", uri=True)
    yield conn
    conn.close()


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def fixture_model(fixture_db_path):
    """Fixture semantic model checked against the fixture DB (types, sample values)."""
    from llm_bi.semantic import check_schema, load_model

    conn = sqlite3.connect(f"file:{fixture_db_path}?mode=ro", uri=True)
    try:
        return check_schema(load_model(FIXTURES / "model.yaml"), conn)
    finally:
        conn.close()


@pytest.fixture(scope="session")
def sample_db_path(tmp_path_factory) -> Path:
    from scripts.seed_sample_db import seed

    return seed(tmp_path_factory.mktemp("sample") / "data.db")


@pytest.fixture(scope="session")
def sample_model(sample_db_path):
    from llm_bi.semantic import check_schema, load_model

    conn = sqlite3.connect(f"file:{sample_db_path}?mode=ro", uri=True)
    try:
        return check_schema(load_model(ROOT / "semantic"), conn)
    finally:
        conn.close()
