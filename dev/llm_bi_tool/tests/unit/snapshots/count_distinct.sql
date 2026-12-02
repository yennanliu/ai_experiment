SELECT COALESCE(orders.status, '(unknown)') AS status, COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END) AS order_count FROM orders GROUP BY 1 ORDER BY order_count DESC LIMIT 1000
