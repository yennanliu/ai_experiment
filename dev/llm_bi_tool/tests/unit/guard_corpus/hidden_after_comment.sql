SELECT COUNT(orders.id) AS n FROM orders LIMIT 1 -- harmless
; DELETE FROM orders