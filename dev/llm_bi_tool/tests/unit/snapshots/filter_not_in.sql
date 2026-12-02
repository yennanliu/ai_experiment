SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders WHERE NOT orders.status IN (:p0) LIMIT 1000
