"""B5: numbered SQL migrations for app.db (tech design §6)."""

import sqlite3

import pytest

from llm_bi.store.db import connect
from llm_bi.store.migrate import MIGRATIONS_DIR, MigrationError, migrate


def tables(conn):
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def user_version(conn):
    return conn.execute("PRAGMA user_version").fetchone()[0]


def test_empty_db_reaches_latest(tmp_path):
    conn = connect(tmp_path / "app.db")
    latest = len(list(MIGRATIONS_DIR.glob("*.sql")))
    assert migrate(conn) == latest == user_version(conn)
    assert {"reports", "report_versions", "query_log", "semantic_models"} <= tables(conn)


def test_rerun_is_a_noop(tmp_path):
    conn = connect(tmp_path / "app.db")
    first = migrate(conn)
    conn.execute("INSERT INTO semantic_models VALUES ('h', 1, 'x', '2026-01-01T00:00:00+08:00')")
    conn.commit()
    assert migrate(conn) == first
    assert conn.execute("SELECT COUNT(*) FROM semantic_models").fetchone()[0] == 1


def test_applies_only_newer_files_in_order(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "0001_a.sql").write_text("CREATE TABLE a (x INTEGER);")
    conn = connect(tmp_path / "app.db")
    assert migrate(conn, mdir) == 1
    (mdir / "0002_b.sql").write_text("CREATE TABLE b (x INTEGER);\nINSERT INTO a VALUES (1);")
    (mdir / "0003_c.sql").write_text("-- a comment; with a semicolon\nCREATE TABLE c (y TEXT DEFAULT ';');")
    assert migrate(conn, mdir) == 3
    assert {"a", "b", "c"} <= tables(conn)
    assert conn.execute("SELECT COUNT(*) FROM a").fetchone()[0] == 1


def test_failing_migration_rolls_back(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "0001_ok.sql").write_text("CREATE TABLE a (x INTEGER);")
    (mdir / "0002_bad.sql").write_text("CREATE TABLE b (x INTEGER);\nINSERT INTO nowhere VALUES (1);")
    conn = connect(tmp_path / "app.db")
    with pytest.raises(MigrationError) as e:
        migrate(conn, mdir)
    assert "0002_bad.sql" in str(e.value)
    assert user_version(conn) == 1          # 0001 applied and kept
    assert "b" not in tables(conn)          # 0002 fully undone


def test_badly_named_file_is_an_error(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "init.sql").write_text("SELECT 1;")
    with pytest.raises(MigrationError):
        migrate(connect(tmp_path / "app.db"), mdir)


def test_gap_in_numbers_is_an_error(tmp_path):
    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "0001_a.sql").write_text("CREATE TABLE a (x INTEGER);")
    (mdir / "0003_c.sql").write_text("CREATE TABLE c (x INTEGER);")
    with pytest.raises(MigrationError):
        migrate(connect(tmp_path / "app.db"), mdir)


def test_connect_enforces_foreign_keys(tmp_path):
    conn = connect(tmp_path / "app.db")
    migrate(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO report_versions (report_id, version, doc, spec_format, semantic_hash, source, created_at)"
            " VALUES (99, 1, '{}', 1, 'nope', 'ui', 'now')"
        )
