from pathlib import Path

import pytest

from llm_bi.settings import Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.data_db_path == Path("data/data.db")
    assert s.app_db_path == Path("data/app.db")
    assert s.semantic_dir == Path("semantic")
    assert s.tz == "Asia/Taipei"
    assert s.strict_schema is False
    assert s.llm_provider == "anthropic"
    assert s.llm_model
    assert s.llm_api_key is None


def test_reads_env():
    s = Settings.from_env(
        {
            "DATA_DB_PATH": "/tmp/d.db",
            "APP_DB_PATH": "/tmp/a.db",
            "SEMANTIC_DIR": "/tmp/sem",
            "TZ": "UTC",
            "STRICT_SCHEMA": "true",
            "LLM_PROVIDER": "fake",
            "LLM_MODEL": "some-model",
            "LLM_API_KEY": "k",
        }
    )
    assert s.data_db_path == Path("/tmp/d.db")
    assert s.app_db_path == Path("/tmp/a.db")
    assert s.semantic_dir == Path("/tmp/sem")
    assert s.tz == "UTC"
    assert s.strict_schema is True
    assert s.llm_provider == "fake"
    assert s.llm_model == "some-model"
    assert s.llm_api_key == "k"


@pytest.mark.parametrize("raw, expected", [("1", True), ("yes", True), ("TRUE", True), ("0", False), ("false", False), ("", False)])
def test_bool_parsing(raw, expected):
    assert Settings.from_env({"STRICT_SCHEMA": raw}).strict_schema is expected


def test_rejects_unknown_provider():
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        Settings.from_env({"LLM_PROVIDER": "nope"})


def test_rejects_unknown_timezone():
    with pytest.raises(ValueError, match="TZ"):
        Settings.from_env({"TZ": "Mars/Olympus"})
