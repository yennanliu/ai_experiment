SELECT STRFTIME('%Y-01-01', orders.created_at) AS year, SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders GROUP BY 1 ORDER BY year ASC NULLS LAST LIMIT 1000
