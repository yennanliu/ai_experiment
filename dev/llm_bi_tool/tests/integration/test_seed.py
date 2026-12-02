import hashlib
import sqlite3

from scripts.seed_sample_db import seed


def dump_hash(path):
    conn = sqlite3.connect(path)
    digest = hashlib.sha256("\n".join(conn.iterdump()).encode()).hexdigest()
    conn.close()
    return digest


def test_seed_is_deterministic(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    seed(a, rng_seed=42)
    seed(b, rng_seed=42)
    assert dump_hash(a) == dump_hash(b)
    assert a.read_bytes() == b.read_bytes()


def test_seed_differs_with_other_seed(tmp_path):
    seed(tmp_path / "a.db", rng_seed=1)
    seed(tmp_path / "b.db", rng_seed=2)
    assert dump_hash(tmp_path / "a.db") != dump_hash(tmp_path / "b.db")


def test_seed_has_realistic_volume(tmp_path):
    path = tmp_path / "s.db"
    seed(path, rng_seed=42)
    conn = sqlite3.connect(path)
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ["customers", "orders", "products"]}
    assert counts["customers"] >= 100
    assert counts["orders"] >= 2000
    assert counts["products"] >= 10
    statuses = {r[0] for r in conn.execute("SELECT DISTINCT status FROM orders")}
    assert statuses == {"paid", "cancelled", "refunded"}
    first, last = conn.execute("SELECT MIN(created_at), MAX(created_at) FROM orders").fetchone()
    assert first.startswith("2025-01") and last < "2026-12-01"


def test_seed_overwrites_existing_file(tmp_path):
    path = tmp_path / "s.db"
    path.write_text("not a database")
    seed(path, rng_seed=42)
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM orders").fetchone()[0] > 0


def test_cli_writes_requested_path(tmp_path, capsys):
    from scripts.seed_sample_db import main

    out = tmp_path / "nested" / "x.db"
    main(["--out", str(out), "--seed", "7"])
    assert out.is_file()
    assert str(out) in capsys.readouterr().out
