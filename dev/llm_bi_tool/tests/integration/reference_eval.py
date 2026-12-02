"""A deliberately naive, SQL-free evaluator for the fixture model (test-only).

It answers the same questions as compiled SQL by looping over Python dicts,
using its own hand-written definitions of every metric and dimension. If the
compiler and this disagree, one of them is wrong (tech design §13).
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections import defaultdict

STRING_DIMS = {"region", "status", "price_band", "cohort_month", "product_category", "product_tag"}


def _band(amount):
    if amount is None:
        return None
    if amount < 500:
        return "small"
    if amount < 2000:
        return "medium"
    return "large"


DIMS = {
    "region": lambda r: r["customers"].get("region"),
    "status": lambda r: r["orders"].get("status"),
    "price_band": lambda r: _band(r["orders"].get("amount")),
    "order_amount": lambda r: r["orders"].get("amount"),
    "cohort_month": lambda r: (r["customer_stats"].get("first_order_at") or "")[:7] or None,
    "product_category": lambda r: r["products"].get("category"),
}


def _paid(r):
    return r["orders"].get("status") == "paid"


def _sum(values):
    values = [v for v in values if v is not None]
    return sum(values) if values else None


def _revenue(rows):
    return _sum(r["orders"]["amount"] for r in rows if _paid(r))


def _order_count(rows):
    return len({r["orders"]["id"] for r in rows if _paid(r)})


def _aov(rows):
    revenue, count = _revenue(rows), _order_count(rows)
    return revenue / count if revenue is not None and count else None


def _avg_orders(rows):
    values = [r["customer_stats"]["paid_orders"] for r in rows if r["customer_stats"]]
    return sum(values) / len(values) if values else None


METRICS = {
    "revenue": _revenue,
    "order_count": _order_count,
    "aov": _aov,
    "items_sold": lambda rows: _sum(r["order_items"]["quantity"] for r in rows if _paid(r)),
    "customer_count": lambda rows: len({r["customers"]["id"] for r in rows if r["customers"]}),
    "avg_orders_per_customer": _avg_orders,
}

TIME_COLUMN = {"orders": ("orders", "created_at"), "customers": ("customers", "created_at")}


def bucket(grain: str, ts: str) -> str:
    day = dt.date.fromisoformat(ts[:10])
    if grain == "day":
        start = day
    elif grain == "week":
        start = day - dt.timedelta(days=day.weekday())
    elif grain == "month":
        start = day.replace(day=1)
    elif grain == "quarter":
        start = dt.date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)
    else:
        start = dt.date(day.year, 1, 1)
    return start.isoformat()


def _passes(value, op, values) -> bool:
    if op == "is_null":
        return value is None
    if op == "is_not_null":
        return value is not None
    if value is None:
        return False
    if op == "=":
        return value == values[0]
    if op == "!=":
        return value != values[0]
    if op == "in":
        return value in values
    if op == "not_in":
        return value not in values
    if op == "between":
        return values[0] <= value <= values[1]
    return {">": value > values[0], ">=": value >= values[0], "<": value < values[0], "<=": value <= values[0]}[op]


class Reference:
    def __init__(self, conn: sqlite3.Connection):
        conn.row_factory = sqlite3.Row

        def table(name):
            return [dict(r) for r in conn.execute(f"SELECT * FROM {name}")]

        self.customers = {c["id"]: c for c in table("customers")}
        self.orders = table("orders")
        self.orders_by_id = {o["id"]: o for o in self.orders}
        self.items = table("order_items")
        self.products = {p["id"]: p for p in table("products")}
        conn.row_factory = None

        stats = defaultdict(lambda: {"paid_orders": 0, "first_order_at": None})
        for o in self.orders:
            if o["status"] == "paid" and o["customer_id"] is not None:
                s = stats[o["customer_id"]]
                s["customer_id"] = o["customer_id"]
                s["paid_orders"] += 1
                if s["first_order_at"] is None or o["created_at"] < s["first_order_at"]:
                    s["first_order_at"] = o["created_at"]
        self.stats = dict(stats)

    def _rows(self, base: str) -> list[dict]:
        def joined(order):
            cid = order["customer_id"] if order else None
            return {
                "orders": order or {},
                "customers": self.customers.get(cid, {}),
                "customer_stats": self.stats.get(cid, {}),
            }

        if base == "orders":
            return [joined(o) for o in self.orders]
        if base == "order_items":
            out = []
            for item in self.items:
                row = joined(self.orders_by_id.get(item["order_id"]))
                row.update(order_items=item, products=self.products.get(item["product_id"], {}))
                out.append(row)
            return out
        if base == "customers":
            return [{"customers": c, "customer_stats": self.stats.get(c["id"], {}), "orders": {}} for c in self.customers.values()]
        if base == "customer_stats":
            return [{"customer_stats": s, "customers": self.customers.get(cid, {}), "orders": {}} for cid, s in self.stats.items()]
        raise ValueError(base)

    def evaluate(self, v) -> list[list]:
        """Rows for a ValidatedSpec, in compiler column order (time, dims, metrics, transforms)."""
        pop = any(t.type == "period_over_period" for t in v.transforms)
        if not pop or not (v.time and v.time.start):
            return _with_transforms(v, self._evaluate(v, v.time.start if v.time else None))
        # Period-over-period: group without the range start (so earlier periods exist to
        # compare with), compute the change, then keep only the buckets inside the range.
        # Rows of the first bucket that fall before the range start stay out, as without the transform.
        gap = (bucket(v.time.grain, v.time.start.isoformat()), v.time.start.isoformat())
        everything = _with_transforms(v, self._evaluate(v, None, gap))
        shown = {tuple(r[: 1 + len(v.dimensions)]) for r in self._evaluate(v, v.time.start)}
        result = [r for r in everything if tuple(r[: 1 + len(v.dimensions)]) in shown]
        # pct_of_total must be shares of what's shown: recompute it on the kept rows only.
        return _with_transforms(v, [r[: _base_width(v)] for r in result], only="pct_of_total", keep=result)

    def _evaluate(self, v, start, gap=None) -> list[list]:
        rows = self._rows(v.base_table)
        if v.time and (v.time.start or v.time.end):
            table, column = TIME_COLUMN[v.base_table]
            rows = [r for r in rows if (start is None or start.isoformat() <= r[table][column])
                    and r[table][column] < v.time.end.isoformat()
                    and not (gap and gap[0] <= r[table][column][:10] < gap[1])]
        for f in v.filters:
            rows = [r for r in rows if _passes(DIMS[f.field](r), f.op, f.values)]

        groups: dict[tuple, list] = defaultdict(list)
        for r in rows:
            key = []
            if v.time and v.time.grain:
                table, column = TIME_COLUMN[v.base_table]
                key.append(bucket(v.time.grain, r[table][column]))
            for name in v.dimensions:
                value = DIMS[name](r)
                key.append("(unknown)" if value is None and name in STRING_DIMS else value)
            groups[tuple(key)].append(r)
        if not (v.time and v.time.grain) and not v.dimensions and not groups:
            groups[()] = []  # an aggregate with no GROUP BY always returns one row
        return [list(key) + [METRICS[m](members) for m in v.metrics] for key, members in groups.items()]


def _base_width(v) -> int:
    return (1 if v.time and v.time.grain else 0) + len(v.dimensions) + len(v.metrics)


def previous_bucket(grain: str, label: str) -> str:
    day = dt.date.fromisoformat(label)
    if grain == "day":
        return (day - dt.timedelta(days=1)).isoformat()
    if grain == "week":
        return (day - dt.timedelta(days=7)).isoformat()
    months = {"month": 1, "quarter": 3, "year": 12}[grain]
    index = day.year * 12 + day.month - 1 - months
    return dt.date(index // 12, index % 12 + 1, 1).isoformat()


def _with_transforms(v, rows: list[list], only: str | None = None, keep: list[list] | None = None) -> list[list]:
    """Append one column per transform; `keep` supplies already computed values for the others."""
    has_grain = bool(v.time and v.time.grain)
    n_keys = (1 if has_grain else 0) + len(v.dimensions)
    out = []
    for i, row in enumerate(rows):
        extra = []
        for j, t in enumerate(v.transforms):
            m = n_keys + v.metrics.index(t.metric)
            if only and t.type != only:
                extra.append(keep[i][_base_width(v) + j])
            elif t.type == "pct_of_total":
                peers = [r[m] for r in rows if (not has_grain or r[0] == row[0]) and r[m] is not None]
                total = sum(peers) if peers else None
                extra.append(None if row[m] is None or not total else row[m] / total)
            else:
                prev_key = (previous_bucket(v.time.grain, row[0]), *row[1:n_keys])
                prev = next((r for r in rows if tuple(r[:n_keys]) == prev_key), None)
                extra.append(None if prev is None or row[m] is None or not prev[m] else row[m] / prev[m] - 1)
        out.append(row + extra)
    return out
