SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue, COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END) AS order_count FROM orders LIMIT 1000
