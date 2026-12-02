SELECT CAST(SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) * 1.0 AS REAL) / NULLIF(COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END), 0) AS aov FROM orders LIMIT 1000
