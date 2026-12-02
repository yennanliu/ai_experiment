"""Build the sample e-commerce database used for demos and manual testing.

    uv run python scripts/seed_sample_db.py [--out data/data.db] [--seed 42]

Deterministic: the same seed always produces a byte-identical file.
The schema matches tests/fixtures/build.sql (checked by a test).
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE customers (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  region     TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE products (
  id       INTEGER PRIMARY KEY,
  name     TEXT NOT NULL,
  category TEXT NOT NULL,
  price    REAL NOT NULL
);
CREATE TABLE orders (
  id          INTEGER PRIMARY KEY,
  customer_id INTEGER REFERENCES customers(id),
  status      TEXT NOT NULL,
  amount      REAL,
  created_at  TEXT NOT NULL
);
CREATE TABLE order_items (
  id         INTEGER PRIMARY KEY,
  order_id   INTEGER NOT NULL REFERENCES orders(id),
  product_id INTEGER NOT NULL REFERENCES products(id),
  quantity   INTEGER NOT NULL,
  amount     REAL NOT NULL
);
CREATE TABLE product_tags (
  product_id INTEGER NOT NULL REFERENCES products(id),
  tag        TEXT NOT NULL,
  PRIMARY KEY (product_id, tag)
);
"""

REGIONS = ["North", "South", "East", "West"]
FIRST = ["Amy", "Ben", "Chen", "Dina", "Eli", "Fay", "Gus", "Hana", "Ivan", "Jia", "Kai", "Lin", "Mei", "Noah", "Olga", "Pei"]
LAST = ["Wang", "Lee", "Chang", "Lin", "Smith", "Garcia", "Kim", "Sato", "Nguyen", "Brown"]
PRODUCTS = [
    ("Widget", "tools", 50.0), ("Gadget", "tools", 120.0), ("Gizmo", "toys", 600.0), ("Sprocket", "parts", 15.0),
    ("Doohickey", "toys", 35.0), ("Thingamajig", "home", 240.0), ("Whatsit", "home", 80.0), ("Contraption", "tools", 980.0),
    ("Gubbins", "parts", 9.5), ("Kit Pro", "tools", 1500.0), ("Puzzle Box", "toys", 45.0), ("Lamp", "home", 310.0),
]
TAGS = ["sale", "new", "premium", "bundle", "eco"]
START = datetime(2025, 1, 1)
END = datetime(2026, 12, 1)  # exclusive: data stops before the current month


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def seed(out: Path, rng_seed: int = 42, customers: int = 200, orders: int = 4000) -> Path:
    rng = random.Random(rng_seed)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)

    conn = sqlite3.connect(out)
    conn.executescript(SCHEMA_SQL)
    span = (END - START).total_seconds()

    customer_rows = []
    for cid in range(1, customers + 1):
        region = rng.choice(REGIONS) if rng.random() > 0.03 else None
        created = START + timedelta(seconds=rng.uniform(0, span * 0.8))
        customer_rows.append((cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", region, _ts(created)))
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customer_rows)

    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", [(i, *p) for i, p in enumerate(PRODUCTS, start=1)])
    tag_rows = sorted({(pid, rng.choice(TAGS)) for pid in range(1, len(PRODUCTS) + 1) for _ in range(rng.randint(1, 3))})
    conn.executemany("INSERT INTO product_tags VALUES (?, ?)", tag_rows)

    order_rows, item_rows = [], []
    for oid in range(1, orders + 1):
        # Mild growth over time: later dates are a bit more likely.
        created = START + timedelta(seconds=span * (rng.random() ** 0.8))
        customer = None if rng.random() < 0.02 else rng.randint(1, customers)
        status = rng.choices(["paid", "cancelled", "refunded"], weights=[90, 6, 4])[0]
        total = 0.0
        for _ in range(rng.randint(1, 3)):
            pid = rng.randint(1, len(PRODUCTS))
            qty = rng.randint(1, 4)
            amount = round(PRODUCTS[pid - 1][2] * qty, 2)
            total += amount
            item_rows.append((len(item_rows) + 1, oid, pid, qty, amount))
        order_rows.append((oid, customer, status, round(total, 2), _ts(created)))
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", order_rows)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", item_rows)

    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/data.db"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    path = seed(args.out, rng_seed=args.seed)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
