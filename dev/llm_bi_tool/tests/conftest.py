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
