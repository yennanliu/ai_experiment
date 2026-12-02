"""Relative date ranges and time buckets (tech design §3.6 date conventions).

All ranges are half-open [start, end). `now` should be in the configured
time zone: its local date is "today".
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

UNITS = ("day", "week", "month", "quarter", "year")
_LAST_N = re.compile(r"^last_(\d+)_(days|weeks|months|quarters|years)$")
_SINGLE = re.compile(r"^(this|last)_(week|month|quarter|year)$")
MAX_N = 10000


class UnknownRange(ValueError):
    pass


def period_start(unit: str, day: date) -> date:
    if unit == "day":
        return day
    if unit == "week":
        return day - timedelta(days=day.weekday())
    if unit == "month":
        return day.replace(day=1)
    if unit == "quarter":
        return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)
    if unit == "year":
        return date(day.year, 1, 1)
    raise ValueError(unit)


def shift(unit: str, start: date, n: int) -> date:
    """Move a period start by n periods (n may be negative)."""
    if unit == "day":
        return start + timedelta(days=n)
    if unit == "week":
        return start + timedelta(weeks=n)
    months = {"month": 1, "quarter": 3, "year": 12}[unit] * n
    index = start.year * 12 + start.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def resolve_range(keyword: str, now: datetime) -> tuple[date | None, date | None]:
    today = now.date()
    if keyword == "all_time":
        return None, None
    if keyword == "today":
        return today, today + timedelta(days=1)
    if keyword == "yesterday":
        return today - timedelta(days=1), today
    if match := _SINGLE.match(keyword):
        which, unit = match.groups()
        current = period_start(unit, today)
        if which == "this":
            return current, today + timedelta(days=1)
        return shift(unit, current, -1), current
    if match := _LAST_N.match(keyword):
        n, unit = int(match.group(1)), match.group(2)[:-1]
        if not 1 <= n <= MAX_N:
            raise UnknownRange(keyword)
        current = period_start(unit, today)
        return shift(unit, current, -n), current
    raise UnknownRange(keyword)


def bucket_count(grain: str, start: date, end: date) -> int:
    """Number of grain buckets touching [start, end)."""
    first = period_start(grain, start)
    last = period_start(grain, end - timedelta(days=1))
    if grain == "day":
        return (last - first).days + 1
    if grain == "week":
        return (last - first).days // 7 + 1
    months = (last.year - first.year) * 12 + last.month - first.month
    return months // {"month": 1, "quarter": 3, "year": 12}[grain] + 1


KEYWORDS_HELP = (
    "today, yesterday, this_week|month|quarter|year, last_week|month|quarter|year, "
    "last_N_days|weeks|months|quarters|years, all_time"
)
