SELECT SUM(CASE WHEN orders.status = 'paid' THEN order_items.quantity END) AS items_sold FROM order_items LEFT JOIN orders ON order_items.order_id = orders.id LIMIT 1000
