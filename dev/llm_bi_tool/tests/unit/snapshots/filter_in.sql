SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders LEFT JOIN customers ON orders.customer_id = customers.id WHERE customers.region IN (:p0, :p1) LIMIT 1000
