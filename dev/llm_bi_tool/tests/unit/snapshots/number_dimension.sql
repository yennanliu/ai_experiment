SELECT orders.amount AS order_amount, COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END) AS order_count FROM orders GROUP BY 1 ORDER BY order_count DESC LIMIT 1000
