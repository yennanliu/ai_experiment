WITH x AS (SELECT 1 AS n) INSERT INTO orders (id, status, created_at) SELECT n, 'paid', '2026' FROM x
