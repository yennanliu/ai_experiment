"""Helpers for NL tests: scripted LLM actions."""


def action(intent, message="ok", **fields):
    """A complete Action as the LLM returns it (every key present, unused ones null)."""
    out = {"intent": intent, "message": message, "title": None, "report_name": None, "chart_id": None,
           "query_spec": None, "viz_spec": None, "options": None, "suggestions": None}
    out.update(fields)
    return out


def qs(metrics, dimensions=None, grain=None, range=None, start=None, end=None, filters=None, sort=None,
       limit=None, transforms=None):
    """A query spec in the LLM output shape (all keys present, nulls for unused)."""
    return {"metrics": metrics, "dimensions": dimensions or [],
            "time": None if grain is None and range is None and start is None else
            {"grain": grain, "range": range, "start": start, "end": end},
            "filters": filters or [], "sort": sort or [], "limit": limit, "transforms": transforms or []}
