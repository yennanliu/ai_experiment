SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders LEFT JOIN customers ON orders.customer_id = customers.id WHERE NOT customers.region IS NULL LIMIT 1000
