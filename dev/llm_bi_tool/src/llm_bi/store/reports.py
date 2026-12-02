"""Reports with append-only versions (tech design §7).

A report is one JSON document; every change inserts a new immutable row in
report_versions. Nothing here ever UPDATEs or DELETEs a version row.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from datetime import datetime

from llm_bi.store import spec_upgrades
from llm_bi.store.diff import diff_docs, summarize


class StoreError(Exception):
    """A store failure with a contract error code (error_codes.json, stage 'store')."""

    def __init__(self, code: str, message: str, path: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.path = path

    def to_dict(self) -> dict:
        return {"stage": "store", "code": self.code, "message": self.message, "suggestions": [], "path": self.path}


class ReportStore:
    def __init__(self, conn: sqlite3.Connection, model_hash: str, now: Callable[[], datetime]):
        self.conn = conn
        self.model_hash = model_hash
        self.now = now

    # --- helpers -------------------------------------------------------------

    def _ts(self) -> str:
        return self.now().isoformat(timespec="seconds")

    def _tx(self):
        return _Transaction(self.conn)

    def _report(self, report_id: int, active: bool = False) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if row is None or (active and row["deleted_at"] is not None):
            raise StoreError("report_not_found", f"Report {report_id} not found.")
        return row

    def _version(self, report_id: int, version: int) -> sqlite3.Row:
        row = self.conn.execute(
            "SELECT * FROM report_versions WHERE report_id = ? AND version = ?", (report_id, version)
        ).fetchone()
        if row is None:
            raise StoreError("version_not_found", f"Report {report_id} has no version {version}.")
        return row

    def _check_name(self, name: str, path: str, report_id: int | None = None, hint: str = "") -> None:
        row = self.conn.execute(
            "SELECT id FROM reports WHERE name = ? AND deleted_at IS NULL AND id IS NOT ?", (name, report_id)
        ).fetchone()
        if row is not None:
            raise StoreError("name_taken", f"An active report is already called '{name}'.{hint}", path)

    def chart(self, report_id: int, chart_id: str) -> tuple[dict, dict]:
        """(report at its current version, the chart) or chart_not_found."""
        report = self.get(report_id)
        for c in report["doc"]["charts"]:
            if c["id"] == chart_id:
                return report, c
        raise StoreError("chart_not_found", f"Report {report_id} has no chart {chart_id}.")

    def _check_base(self, report: sqlite3.Row, base_version: int) -> None:
        if base_version != report["current_version"]:
            raise StoreError(
                "version_conflict",
                f"This report changed elsewhere (now at version {report['current_version']}, "
                f"you edited version {base_version}). Reload the latest version.",
                "base_version",
            )

    def _insert_version(self, report_id, version, parent, doc, source, prompt, summary, ts) -> None:
        if self.conn.execute("SELECT 1 FROM semantic_models WHERE hash = ?", (self.model_hash,)).fetchone() is None:
            raise StoreError("model_not_registered", "The current semantic model is not registered in app.db.")
        self.conn.execute(
            "INSERT INTO report_versions (report_id, version, parent_version, doc, spec_format, semantic_hash,"
            " source, prompt, change_summary, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (report_id, version, parent, json.dumps(doc, ensure_ascii=False), doc["spec_format"],
             self.model_hash, source, prompt, summary, ts),
        )

    def _doc(self, row: sqlite3.Row) -> dict:
        return spec_upgrades.upgrade(json.loads(row["doc"]))[0]

    def _shape(self, report: sqlite3.Row, version: sqlite3.Row) -> dict:
        return {
            "id": report["id"],
            "name": report["name"],
            "version": version["version"],
            "current_version": report["current_version"],
            "doc": self._doc(version),
            "model_changed": version["semantic_hash"] != self.model_hash,
            "created_at": report["created_at"],
            "updated_at": report["updated_at"],
            "deleted_at": report["deleted_at"],
        }

    # --- semantic models -------------------------------------------------------

    def register_model(self, hash_: str, version: int | None, content: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO semantic_models (hash, version, content, loaded_at) VALUES (?, ?, ?, ?)",
            (hash_, version, content, self._ts()),
        )

    # --- operations ------------------------------------------------------------

    def create(self, name: str, description: str | None = None, charts: list | None = None,
               source: str = "ui", prompt: str | None = None) -> dict:
        doc = {"spec_format": spec_upgrades.CURRENT_SPEC_FORMAT, "name": name, "charts": list(charts or [])}
        if description is not None:
            doc["description"] = description
        ts = self._ts()
        with self._tx():
            self._check_name(name, "name")
            cur = self.conn.execute(
                "INSERT INTO reports (name, current_version, created_at, updated_at) VALUES (?, 1, ?, ?)", (name, ts, ts)
            )
            report_id = cur.lastrowid
            self._insert_version(report_id, 1, None, doc, source, prompt, "Created report", ts)
        return self.get(report_id)

    def get(self, report_id: int, version: int | None = None) -> dict:
        report = self._report(report_id)
        return self._shape(report, self._version(report_id, version or report["current_version"]))

    def save(self, report_id: int, base_version: int, doc: dict, source: str, prompt: str | None = None) -> dict:
        doc, _ = spec_upgrades.upgrade(doc)
        ts = self._ts()
        with self._tx():
            report = self._report(report_id, active=True)
            self._check_base(report, base_version)
            self._check_name(doc["name"], "doc.name", report_id)
            current = self._version(report_id, base_version)
            stored = json.loads(current["doc"])
            previous, upgraded = spec_upgrades.upgrade(stored)
            parent = base_version
            if upgraded:
                parent += 1
                self._insert_version(report_id, parent, base_version, previous, "upgrade", None,
                                     f"Upgraded to spec format {previous['spec_format']}", ts)
            summary = summarize(diff_docs(previous, doc))
            self._insert_version(report_id, parent + 1, parent, doc, source, prompt, summary, ts)
            self.conn.execute(
                "UPDATE reports SET name = ?, current_version = ?, updated_at = ? WHERE id = ?",
                (doc["name"], parent + 1, ts, report_id),
            )
        return self.get(report_id)

    def restore(self, report_id: int, version: int, base_version: int) -> dict:
        ts = self._ts()
        with self._tx():
            report = self._report(report_id, active=True)
            old = self._doc(self._version(report_id, version))
            self._check_base(report, base_version)
            self._check_name(old["name"], "name", report_id)
            current = self._doc(self._version(report_id, base_version))
            changes = diff_docs(current, old)
            summary = f"Restored version {version}" + (f": {summarize(changes)}" if changes else "")
            new = base_version + 1
            self._insert_version(report_id, new, base_version, old, "restore", None, summary, ts)
            self.conn.execute(
                "UPDATE reports SET name = ?, current_version = ?, updated_at = ? WHERE id = ?",
                (old["name"], new, ts, report_id),
            )
        return self.get(report_id)

    def delete(self, report_id: int) -> dict:
        ts = self._ts()
        with self._tx():
            self._report(report_id, active=True)
            self.conn.execute("UPDATE reports SET deleted_at = ? WHERE id = ?", (ts, report_id))
        return {"id": report_id, "deleted_at": ts}

    def undelete(self, report_id: int) -> dict:
        with self._tx():
            report = self._report(report_id)
            if report["deleted_at"] is not None:
                self._check_name(report["name"], None, report_id, hint=" Rename it first.")
                self.conn.execute("UPDATE reports SET deleted_at = NULL WHERE id = ?", (report_id,))
        return self.get(report_id)

    def list(self, deleted: bool = False) -> dict:
        rows = self.conn.execute(
            "SELECT r.*, v.doc FROM reports r JOIN report_versions v"
            " ON v.report_id = r.id AND v.version = r.current_version"
            f" WHERE r.deleted_at IS {'NOT ' if deleted else ''}NULL"
            " ORDER BY r.updated_at DESC, r.id DESC"
        ).fetchall()
        return {"reports": [
            {"id": r["id"], "name": r["name"], "current_version": r["current_version"],
             "chart_count": len(json.loads(r["doc"])["charts"]), "updated_at": r["updated_at"], "deleted_at": r["deleted_at"]}
            for r in rows
        ]}

    def versions(self, report_id: int) -> dict:
        report = self._report(report_id)
        rows = self.conn.execute(
            "SELECT * FROM report_versions WHERE report_id = ? ORDER BY version DESC", (report_id,)
        ).fetchall()
        return {
            "report_id": report_id,
            "current_version": report["current_version"],
            "versions": [
                {"version": r["version"], "parent_version": r["parent_version"], "source": r["source"],
                 "prompt": r["prompt"], "change_summary": r["change_summary"], "created_at": r["created_at"],
                 "model_changed": r["semantic_hash"] != self.model_hash}
                for r in rows
            ],
        }

    def diff(self, report_id: int, from_version: int, to_version: int) -> dict:
        self._report(report_id)
        docs = []
        for version, param in ((from_version, "from"), (to_version, "to")):
            try:
                docs.append(self._doc(self._version(report_id, version)))
            except StoreError as exc:
                exc.path = param
                raise
        a, b = docs
        return {"report_id": report_id, "from": from_version, "to": to_version, "changes": diff_docs(a, b)}


class _Transaction:
    """BEGIN IMMEDIATE … COMMIT, or ROLLBACK on any exception (connection is in autocommit mode)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")

    def __exit__(self, exc_type, *_):
        self.conn.execute("ROLLBACK" if exc_type else "COMMIT")
        return False
