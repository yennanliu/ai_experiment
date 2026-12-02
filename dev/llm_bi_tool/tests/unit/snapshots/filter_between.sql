SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders WHERE orders.amount BETWEEN :p0 AND :p1 LIMIT 1000
