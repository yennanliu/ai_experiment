"""B5: report documents are upgraded on read; the upgrade is saved as its own version (tech design §6)."""

import pytest

from llm_bi.store import spec_upgrades
from llm_bi.store.db import connect
from llm_bi.store.migrate import migrate
from llm_bi.store.reports import ReportStore
from llm_bi.store.spec_upgrades import CURRENT_SPEC_FORMAT, SpecFormatError, upgrade
from tests.store_helpers import AOV, HASH_A, REVENUE, Clock, doc


def test_current_doc_is_unchanged():
    d = doc()
    assert upgrade(d) == (d, False)
    assert CURRENT_SPEC_FORMAT == 1


def test_newer_than_known_is_an_error():
    with pytest.raises(SpecFormatError):
        upgrade(doc(spec_format=CURRENT_SPEC_FORMAT + 1))


@pytest.fixture
def format_2(monkeypatch):
    """Pretend format 2 renames viz_spec.type 'kpi' to 'number'."""

    def one_to_two(d):
        for c in d["charts"]:
            if c["viz_spec"]["type"] == "kpi":
                c["viz_spec"]["type"] = "number"
        return d

    monkeypatch.setattr(spec_upgrades, "CURRENT_SPEC_FORMAT", 2)
    monkeypatch.setattr(spec_upgrades, "UPGRADES", {1: one_to_two})


def test_upgrade_steps_in_order_without_mutating_input(format_2):
    old = doc(charts=[REVENUE, AOV])
    new, changed = upgrade(old)
    assert changed and new["spec_format"] == 2
    assert new["charts"][1]["viz_spec"]["type"] == "number"
    assert old["charts"][1]["viz_spec"]["type"] == "kpi"


@pytest.fixture
def store(tmp_path):
    conn = connect(tmp_path / "app.db")
    migrate(conn)
    s = ReportStore(conn, model_hash=HASH_A, now=Clock())
    s.register_model(HASH_A, 1, "v1")
    return s


def test_read_upgrades_without_writing(store, format_2):
    r = store.create("A", charts=[AOV])  # stored as format 2 now; write a format-1 row directly:
    store.conn.execute("UPDATE report_versions SET doc = ?, spec_format = 1 WHERE report_id = ?",
                       ('{"spec_format": 1, "name": "A", "charts": [' + __import__("json").dumps(AOV) + "]}", r["id"]))
    got = store.get(r["id"])
    assert got["doc"]["spec_format"] == 2 and got["doc"]["charts"][0]["viz_spec"]["type"] == "number"
    assert got["version"] == 1 and len(store.versions(r["id"])["versions"]) == 1


def test_next_save_stores_the_upgrade_as_its_own_version(store, format_2):
    import json

    r = store.create("A", charts=[AOV])
    store.conn.execute("UPDATE report_versions SET doc = ?, spec_format = 1 WHERE report_id = ?",
                       (json.dumps(doc(name="A", charts=[AOV], description=None)), r["id"]))
    edited = store.get(r["id"])["doc"]
    edited["charts"].append(REVENUE)
    out = store.save(r["id"], base_version=1, doc=edited, source="ui")
    versions = store.versions(r["id"])["versions"]
    assert [(v["version"], v["source"], v["parent_version"]) for v in versions] == [(3, "ui", 2), (2, "upgrade", 1), (1, "ui", None)]
    assert versions[1]["change_summary"] == "Upgraded to spec format 2"
    assert versions[0]["change_summary"] == "Added chart 'Revenue by region'"
    assert out["version"] == 3
    assert store.get(r["id"], version=2)["doc"]["spec_format"] == 2
    assert json.loads(store.conn.execute("SELECT doc FROM report_versions WHERE version = 1").fetchone()[0])["spec_format"] == 1


def test_incoming_old_format_doc_is_upgraded_before_saving(store, format_2):
    r = store.create("A")
    out = store.save(r["id"], base_version=1, doc=doc(name="A", charts=[AOV], spec_format=1), source="ui")
    assert out["doc"]["spec_format"] == 2 and out["doc"]["charts"][0]["viz_spec"]["type"] == "number"
