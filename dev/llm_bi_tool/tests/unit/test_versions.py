"""B5: reports with append-only versions (tech design §7)."""

import json

import pytest

from llm_bi.store.db import connect
from llm_bi.store.migrate import migrate
from llm_bi.store.reports import ReportStore, StoreError
from tests.contract_helpers import validate_against
from tests.store_helpers import AOV, HASH_A, HASH_B, REVENUE, Clock, chart, doc


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "app.db")
    migrate(c)
    return c


@pytest.fixture
def store(conn):
    s = ReportStore(conn, model_hash=HASH_A, now=Clock())
    s.register_model(HASH_A, 1, "version: 1\n")
    return s


def version_rows(conn):
    return conn.execute("SELECT COUNT(*) FROM report_versions").fetchone()[0]


def code_of(excinfo):
    return excinfo.value.code


# --- create / get ----------------------------------------------------------


def test_create_makes_version_1(store):
    r = store.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    validate_against("report", r)
    assert (r["version"], r["current_version"], r["deleted_at"], r["model_changed"]) == (1, 1, None, False)
    assert r["doc"] == doc()
    assert r["created_at"] == r["updated_at"]
    [v] = store.versions(r["id"])["versions"]
    assert (v["version"], v["parent_version"], v["source"], v["change_summary"]) == (1, None, "ui", "Created report")


def test_create_records_nl_source_and_prompt(store):
    r = store.create("Churn", source="nl", prompt="make a churn report")
    v = store.versions(r["id"])["versions"][0]
    assert (v["source"], v["prompt"]) == ("nl", "make a churn report")
    assert r["doc"] == {"spec_format": 1, "name": "Churn", "charts": []}


def test_get_unknown_report(store):
    with pytest.raises(StoreError) as e:
        store.get(42)
    assert code_of(e) == "report_not_found"
    assert e.value.message == "Report 42 not found."  # wording of the contract examples


def test_get_unknown_version(store):
    r = store.create("A")
    with pytest.raises(StoreError) as e:
        store.get(r["id"], version=9)
    assert code_of(e) == "version_not_found"
    assert e.value.message == f"Report {r['id']} has no version 9."


# --- edit ------------------------------------------------------------------


def test_edit_appends_version_with_parent(store, conn):
    r = store.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    r2 = store.save(r["id"], base_version=1, doc=doc(charts=[REVENUE, AOV]), source="ui")
    assert (r2["version"], r2["current_version"]) == (2, 2)
    assert r2["updated_at"] > r["updated_at"] and r2["created_at"] == r["created_at"]
    v2 = store.versions(r["id"])["versions"][0]
    assert (v2["version"], v2["parent_version"], v2["change_summary"]) == (2, 1, "Added chart 'Average order value'")
    assert store.get(r["id"], version=1)["doc"] == doc()
    assert version_rows(conn) == 2


def test_stale_base_version_is_a_conflict(store):
    r = store.create("Sales Overview", charts=[REVENUE])
    store.save(r["id"], base_version=1, doc=doc(charts=[REVENUE, AOV]), source="ui")
    with pytest.raises(StoreError) as e:
        store.save(r["id"], base_version=1, doc=doc(charts=[chart(REVENUE, type="line")]), source="ui")
    assert code_of(e) == "version_conflict"
    assert e.value.path == "base_version"
    assert e.value.message == "This report changed elsewhere (now at version 2, you edited version 1). Reload the latest version."
    assert store.get(r["id"])["current_version"] == 2


def test_rename_through_doc_updates_name(store):
    r = store.create("Sales Overview", charts=[REVENUE])
    r2 = store.save(r["id"], base_version=1, doc=doc(name="Sales"), source="ui")
    assert r2["name"] == "Sales" and r2["doc"]["name"] == "Sales"
    assert [x["name"] for x in store.list()["reports"]] == ["Sales"]


def test_rename_onto_an_active_name_is_rejected(store):
    store.create("Taken")
    r = store.create("Mine")
    with pytest.raises(StoreError) as e:
        store.save(r["id"], base_version=1, doc=doc(name="Taken"), source="ui")
    assert code_of(e) == "name_taken"
    assert e.value.path == "doc.name"


def test_save_on_deleted_report_is_not_found(store):
    r = store.create("A")
    store.delete(r["id"])
    with pytest.raises(StoreError) as e:
        store.save(r["id"], base_version=1, doc=doc(name="A"), source="ui")
    assert code_of(e) == "report_not_found"


def test_save_without_changes_still_appends(store):
    r = store.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    r2 = store.save(r["id"], base_version=1, doc=doc(), source="ui")
    assert r2["version"] == 2
    assert store.versions(r["id"])["versions"][0]["change_summary"] == "No changes"


# --- restore ---------------------------------------------------------------


def test_restore_copies_old_version_as_new(store, conn):
    r = store.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    store.save(r["id"], base_version=1, doc=doc(charts=[REVENUE, AOV]), source="ui")
    r3 = store.restore(r["id"], version=1, base_version=2)
    assert (r3["version"], r3["current_version"]) == (3, 3)
    assert r3["doc"] == store.get(r["id"], version=1)["doc"]
    v3 = store.versions(r["id"])["versions"][0]
    assert (v3["source"], v3["parent_version"]) == ("restore", 2)
    assert v3["change_summary"] == "Restored version 1: Removed chart 'Average order value'"
    assert version_rows(conn) == 3


def test_restore_checks_base_version_and_version(store):
    r = store.create("A")
    store.save(r["id"], base_version=1, doc=doc(name="A", charts=[REVENUE]), source="ui")
    with pytest.raises(StoreError) as e:
        store.restore(r["id"], version=1, base_version=1)
    assert code_of(e) == "version_conflict"
    with pytest.raises(StoreError) as e:
        store.restore(r["id"], version=7, base_version=2)
    assert code_of(e) == "version_not_found"


def test_restore_of_old_name_respects_uniqueness(store):
    r = store.create("Old")
    store.save(r["id"], base_version=1, doc=doc(name="New"), source="ui")
    store.create("Old")
    with pytest.raises(StoreError) as e:
        store.restore(r["id"], version=1, base_version=2)
    assert code_of(e) == "name_taken"


def test_history_is_never_modified(store, conn):
    r = store.create("A", charts=[REVENUE])
    snapshots = []
    for step in range(4):
        snapshots.append(conn.execute("SELECT * FROM report_versions ORDER BY version").fetchall())
        if step % 2 == 0:
            store.save(r["id"], base_version=step + 1, doc=doc(name="A", charts=[chart(REVENUE, limit=step + 1)]), source="ui")
        else:
            store.restore(r["id"], version=1, base_version=step + 1)
    final = conn.execute("SELECT * FROM report_versions ORDER BY version").fetchall()
    for before in snapshots:
        assert final[: len(before)] == before   # earlier rows untouched, only appended
    assert len(final) == 5


# --- delete / undelete / list ----------------------------------------------


def test_soft_delete_hides_from_list_but_keeps_versions(store):
    a = store.create("A")
    b = store.create("B")
    out = store.delete(a["id"])
    validate_against("delete_response", out)
    assert [x["id"] for x in store.list()["reports"]] == [b["id"]]
    assert [x["id"] for x in store.list(deleted=True)["reports"]] == [a["id"]]
    assert store.get(a["id"])["deleted_at"] == out["deleted_at"]
    assert len(store.versions(a["id"])["versions"]) == 1


def test_delete_twice_is_not_found(store):
    a = store.create("A")
    store.delete(a["id"])
    with pytest.raises(StoreError) as e:
        store.delete(a["id"])
    assert code_of(e) == "report_not_found"


def test_name_unique_only_among_active(store):
    a = store.create("Churn")
    with pytest.raises(StoreError) as e:
        store.create("Churn")
    assert code_of(e) == "name_taken" and e.value.path == "name"
    assert e.value.message == "An active report is already called 'Churn'."
    store.delete(a["id"])
    b = store.create("Churn")
    assert b["id"] != a["id"]


def test_undelete(store):
    a = store.create("A")
    store.delete(a["id"])
    back = store.undelete(a["id"])
    assert back["deleted_at"] is None
    assert [x["id"] for x in store.list()["reports"]] == [a["id"]]
    assert back["current_version"] == 1   # undelete is not a new version


def test_undelete_when_name_taken(store):
    a = store.create("Churn (old)")
    store.delete(a["id"])
    store.create("Churn (old)")
    with pytest.raises(StoreError) as e:
        store.undelete(a["id"])
    assert code_of(e) == "name_taken"
    assert e.value.message == "An active report is already called 'Churn (old)'. Rename it first."


def test_undelete_active_report_is_a_noop(store):
    a = store.create("A")
    assert store.undelete(a["id"])["deleted_at"] is None


def test_list_is_most_recently_updated_first(store):
    a = store.create("A")
    b = store.create("B", charts=[REVENUE, AOV])
    store.save(a["id"], base_version=1, doc=doc(name="A"), source="ui")
    out = store.list()
    validate_against("reports_list", out)
    assert [(x["name"], x["chart_count"], x["current_version"]) for x in out["reports"]] == [("A", 1, 2), ("B", 2, 1)]


def test_unknown_report_everywhere(store):
    for call in (lambda: store.versions(5), lambda: store.delete(5), lambda: store.undelete(5),
                 lambda: store.restore(5, 1, 1), lambda: store.diff(5, 1, 2),
                 lambda: store.save(5, 1, doc(), "ui")):
        with pytest.raises(StoreError) as e:
            call()
        assert code_of(e) == "report_not_found"


# --- versions list, diff, model hash ---------------------------------------


def test_versions_newest_first_and_contract(store):
    r = store.create("A", charts=[REVENUE])
    store.save(r["id"], base_version=1, doc=doc(name="A", charts=[chart(REVENUE, type="line")]), source="nl", prompt="line please")
    out = store.versions(r["id"])
    validate_against("versions_list", out)
    assert out["current_version"] == 2
    assert [v["version"] for v in out["versions"]] == [2, 1]
    assert out["versions"][0]["prompt"] == "line please"


def test_diff_between_versions(store):
    r = store.create("Sales Overview", description="Monthly sales health", charts=[REVENUE])
    store.save(r["id"], base_version=1, doc=doc(charts=[REVENUE, AOV]), source="ui")
    store.save(r["id"], base_version=2, doc=doc(charts=[chart(REVENUE, type="line"), AOV]), source="ui")
    out = store.diff(r["id"], 1, 3)
    validate_against("diff", out)
    assert (out["from"], out["to"]) == (1, 3)
    assert [c["text"] for c in out["changes"]] == ["Chart 'Revenue by region': type bar → line", "Added chart 'Average order value'"]
    with pytest.raises(StoreError) as e:
        store.diff(r["id"], 1, 9)
    assert code_of(e) == "version_not_found"


def test_same_model_hash_is_stored_once(store, conn):
    store.register_model(HASH_A, 1, "version: 1\n")
    store.register_model(HASH_B, 2, "version: 2\n")
    store.register_model(HASH_B, 2, "version: 2\n")
    rows = conn.execute("SELECT hash, version FROM semantic_models ORDER BY version").fetchall()
    assert [tuple(r) for r in rows] == [(HASH_A, 1), (HASH_B, 2)]


def test_model_changed_flag(conn):
    clock = Clock()
    old = ReportStore(conn, model_hash=HASH_A, now=clock)
    old.register_model(HASH_A, 1, "v1")
    r = old.create("A", charts=[REVENUE])
    new = ReportStore(conn, model_hash=HASH_B, now=clock)
    new.register_model(HASH_B, 2, "v2")
    assert new.get(r["id"])["model_changed"] is True
    new.save(r["id"], base_version=1, doc=doc(name="A", charts=[AOV]), source="ui")
    assert new.get(r["id"])["model_changed"] is False
    assert [v["model_changed"] for v in new.versions(r["id"])["versions"]] == [False, True]
    stored = conn.execute("SELECT semantic_hash FROM report_versions ORDER BY version").fetchall()
    assert [s[0] for s in stored] == [HASH_A, HASH_B]


def test_saving_under_an_unregistered_model_is_refused(conn):
    s = ReportStore(conn, model_hash=HASH_B, now=Clock())
    with pytest.raises(StoreError) as e:
        s.create("A")
    assert code_of(e) == "model_not_registered"


def test_docs_are_stored_as_json(store, conn):
    r = store.create("A", charts=[REVENUE])
    raw = conn.execute("SELECT doc, spec_format FROM report_versions WHERE report_id = ?", (r["id"],)).fetchone()
    assert json.loads(raw[0]) == r["doc"] and raw[1] == 1
