"""Shared helpers for store tests: a fake clock, documents and a ready store."""

import copy
import datetime as dt

TZ = dt.timezone(dt.timedelta(hours=8))
HASH_A = "a" * 64
HASH_B = "b" * 64

REVENUE = {
    "id": "c_7f3a",
    "title": "Revenue by region",
    "query_spec": {"metrics": ["revenue"], "dimensions": ["region"], "time": {"grain": "month", "range": "last_3_months"}},
    "viz_spec": {"type": "bar", "x": "month", "y": ["revenue"], "series": "region"},
}
AOV = {
    "id": "c_91b0",
    "title": "Average order value",
    "query_spec": {"metrics": ["aov"], "time": {"grain": "month", "range": "this_month"}},
    "viz_spec": {"type": "kpi", "compare": "period_over_period"},
}


class Clock:
    """Each call advances one minute, so every write has a distinct, ordered time."""

    def __init__(self, start=dt.datetime(2026, 11, 28, 9, 0, tzinfo=TZ)):
        self.t = start

    def __call__(self):
        self.t += dt.timedelta(minutes=1)
        return self.t


def doc(name="Sales Overview", charts=(REVENUE,), description="Monthly sales health", spec_format=1):
    out = {"spec_format": spec_format, "name": name, "charts": copy.deepcopy(list(charts))}
    if description is not None:
        out["description"] = description
    return out


def chart(base, **changes):
    out = copy.deepcopy(base)
    for key, value in changes.items():
        if key in ("type", "x", "y", "series", "stacked", "compare"):
            out["viz_spec"][key] = value
        elif key == "title":
            out["title"] = value
        else:
            if value is None:
                out["query_spec"].pop(key, None)
            else:
                out["query_spec"][key] = value
    return out
