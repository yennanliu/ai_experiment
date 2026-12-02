"""Apply numbered SQL migrations to app.db (tech design §6).

Files are `NNNN_name.sql`, numbered from 0001 without gaps. `PRAGMA user_version`
records the last applied number. Each file runs in its own transaction.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


class MigrationError(Exception):
    pass


def _statements(sql: str) -> list[str]:
    """Split a script into statements (sqlite3.complete_statement understands quotes and comments)."""
    out, buf = [], ""
    for line in sql.splitlines(keepends=True):
        buf += line
        if sqlite3.complete_statement(buf):
            out.append(buf.strip())
            buf = ""
    if buf.strip() and not all(l.strip().startswith("--") or not l.strip() for l in buf.splitlines()):
        out.append(buf.strip())
    return out


def _files(directory: Path) -> list[tuple[int, Path]]:
    files = []
    for path in sorted(directory.glob("*.sql")):
        m = _NAME.match(path.name)
        if not m:
            raise MigrationError(f"Bad migration file name {path.name!r}: expected NNNN_name.sql")
        files.append((int(m.group(1)), path))
    for expected, (number, path) in enumerate(files, start=1):
        if number != expected:
            raise MigrationError(f"Migration numbers must run 0001, 0002, …; found {path.name} where {expected:04d} was expected")
    return files


def migrate(conn: sqlite3.Connection, directory: Path = MIGRATIONS_DIR) -> int:
    """Apply every migration newer than user_version; return the resulting version."""
    files = _files(Path(directory))
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for number, path in files:
        if number <= current:
            continue
        conn.execute("BEGIN")
        try:
            for statement in _statements(path.read_text(encoding="utf-8")):
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {number}")
            conn.execute("COMMIT")
        except sqlite3.Error as exc:
            conn.execute("ROLLBACK")
            raise MigrationError(f"{path.name} failed: {exc}") from exc
        current = number
    return current
