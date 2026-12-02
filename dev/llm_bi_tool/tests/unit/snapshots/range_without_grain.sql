SELECT SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) AS revenue FROM orders WHERE orders.created_at >= :start AND orders.created_at < :end LIMIT 1000
