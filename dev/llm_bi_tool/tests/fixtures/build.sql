-- Fixture database (tech design §13). Every row is here for a reason; later
-- stages hand-compute expected numbers from these rows, so change them only
-- together with tests/fixtures/expected.yaml.
--
-- Timestamps are local time in the configured TZ (Asia/Taipei), stored as
-- 'YYYY-MM-DD HH:MM:SS' text, which is how SQLite date functions read them.

CREATE TABLE customers (
  id         INTEGER PRIMARY KEY,
  name       TEXT NOT NULL,
  region     TEXT,              -- NULL allowed: shows as (unknown)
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
  customer_id INTEGER REFERENCES customers(id),  -- NULL allowed: guest order
  status      TEXT NOT NULL,                     -- paid | cancelled | refunded
  amount      REAL,                              -- NULL allowed: missing amount
  created_at  TEXT NOT NULL
);

CREATE TABLE order_items (
  id         INTEGER PRIMARY KEY,
  order_id   INTEGER NOT NULL REFERENCES orders(id),
  product_id INTEGER NOT NULL REFERENCES products(id),
  quantity   INTEGER NOT NULL,
  amount     REAL NOT NULL
);

CREATE TABLE product_tags (            -- many-to-many with products
  product_id INTEGER NOT NULL REFERENCES products(id),
  tag        TEXT NOT NULL,
  PRIMARY KEY (product_id, tag)
);

INSERT INTO customers (id, name, region, created_at) VALUES
  (1, 'Alice', 'North', '2025-12-15 10:00:00'),
  (2, 'Bob',   'South', '2026-01-10 10:00:00'),
  (3, 'Carol', 'East',  '2024-02-29 09:00:00'),   -- leap day
  (4, 'Dan',   'North', '2026-03-01 10:00:00'),
  (5, 'Eve',   NULL,    '2026-04-01 10:00:00'),   -- no region
  (6, 'Finn',  'north', '2026-05-01 10:00:00');   -- differs from 'North' only in case

INSERT INTO products (id, name, category, price) VALUES
  (1, 'Widget', 'tools', 50.0),
  (2, 'Gadget', 'tools', 120.0),
  (3, 'Gizmo',  'toys',  600.0);

INSERT INTO orders (id, customer_id, status, amount, created_at) VALUES
  ( 1, 1,    'paid',      100.00,  '2025-12-31 23:59:59'),  -- year end
  ( 2, 2,    'paid',      250.00,  '2026-01-01 00:00:00'),  -- year start
  ( 3, 1,    'paid',       80.00,  '2026-01-15 10:00:00'),
  ( 4, 3,    'cancelled', 500.00,  '2026-01-20 12:00:00'),  -- excluded from revenue
  ( 5, 3,    'paid',     1200.00,  '2026-02-28 18:30:00'),  -- 2 items
  ( 6, NULL, 'paid',       60.00,  '2026-03-03 09:00:00'),  -- guest order
  ( 7, 4,    'refunded',  300.00,  '2026-03-10 14:00:00'),  -- excluded from revenue
  ( 8, 4,    'paid',      NULL,    '2026-03-31 23:59:59'),  -- NULL amount, month end
  ( 9, 2,    'paid',     2500.00,  '2026-04-01 00:00:00'),  -- month start
  (10, 5,    'paid',       40.00,  '2026-04-15 08:00:00'),  -- customer without region
  (11, 6,    'paid',      700.00,  '2026-05-20 16:00:00'),  -- region 'north'
  (12, 1,    'paid',      150.00,  '2026-06-30 23:59:59'),
  -- 2026-07: no orders at all
  (13, 2,    'paid',       90.00,  '2026-08-01 00:00:01'),
  (14, 3,    'cancelled',  75.00,  '2026-08-15 11:00:00'),
  (15, 1,    'paid',     1999.99,  '2026-09-30 22:00:00'),  -- just under 'large'
  (16, 4,    'paid',      500.00,  '2026-10-31 23:59:59'),  -- exactly 500: 'medium'
  (17, 5,    'paid',     2000.00,  '2026-11-01 00:00:00'),  -- exactly 2000: 'large'
  (18, NULL, 'refunded',  120.00,  '2026-11-15 13:00:00'),
  (19, 6,    'paid',      330.00,  '2026-11-30 23:59:59'),
  (20, 2,    'paid',      410.00,  '2026-12-01 09:00:00'),  -- current, partial month
  (21, 3,    'paid',       55.00,  '2024-02-29 12:00:00');  -- leap day

INSERT INTO order_items (id, order_id, product_id, quantity, amount) VALUES
  (1,  1, 1, 2,  100.00),
  (2,  2, 2, 1,  120.00),
  (3,  5, 3, 1,  600.00),
  (4,  5, 2, 5,  600.00),
  (5,  9, 3, 4, 2400.00),
  (6, 11, 1, 2,  100.00),
  (7, 17, 3, 3, 1800.00);

INSERT INTO product_tags (product_id, tag) VALUES
  (1, 'sale'),
  (1, 'new'),
  (2, 'sale'),
  (3, 'premium');
