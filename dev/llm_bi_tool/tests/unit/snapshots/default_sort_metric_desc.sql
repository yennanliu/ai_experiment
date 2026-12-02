SELECT COALESCE(orders.status, '(unknown)') AS status, SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders GROUP BY 1 ORDER BY revenue DESC LIMIT 1000
