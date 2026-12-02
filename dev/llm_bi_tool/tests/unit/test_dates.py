"""B2: relative date ranges (tech design §3.6 date conventions).

last_N_<unit> = the N complete periods before the current one.
this_<unit>   = start of the current period up to and including today.
Ranges are [start, end): end is exclusive. Weeks are ISO (Monday start).
"""

import datetime as dt

import pytest

from llm_bi.semantic.dates import UnknownRange, bucket_count, resolve_range

D = dt.date
TZ = dt.timezone(dt.timedelta(hours=8))


def at(y, m, d, hh=10, mm=0):
    return dt.datetime(y, m, d, hh, mm, tzinfo=TZ)


MID = at(2026, 12, 2)            # Wednesday, mid-week, start of month
MONTH_END = at(2026, 4, 30)      # Thursday, last day of a 30-day month
YEAR_END = at(2026, 12, 31)      # Thursday
LEAP = at(2024, 2, 29)           # Thursday, leap day
MONDAY = at(2026, 11, 30)
SUNDAY = at(2026, 11, 29)
LATE = at(2026, 11, 30, 23, 59)  # local 23:59 is still the 30th


CASES = [
    # keyword, now, start, end
    ("today", MID, D(2026, 12, 2), D(2026, 12, 3)),
    ("yesterday", MID, D(2026, 12, 1), D(2026, 12, 2)),
    ("yesterday", at(2026, 1, 1), D(2025, 12, 31), D(2026, 1, 1)),
    ("last_7_days", MID, D(2026, 11, 25), D(2026, 12, 2)),
    ("last_1_days", LEAP, D(2024, 2, 28), D(2024, 2, 29)),
    ("last_30_days", at(2024, 3, 1), D(2024, 1, 31), D(2024, 3, 1)),
    ("this_week", MID, D(2026, 11, 30), D(2026, 12, 3)),
    ("this_week", MONDAY, D(2026, 11, 30), D(2026, 12, 1)),
    ("this_week", SUNDAY, D(2026, 11, 23), D(2026, 11, 30)),
    ("last_week", MID, D(2026, 11, 23), D(2026, 11, 30)),
    ("last_1_weeks", SUNDAY, D(2026, 11, 16), D(2026, 11, 23)),
    ("last_2_weeks", MONDAY, D(2026, 11, 16), D(2026, 11, 30)),
    ("this_month", MID, D(2026, 12, 1), D(2026, 12, 3)),
    ("this_month", MONTH_END, D(2026, 4, 1), D(2026, 5, 1)),
    ("last_month", MID, D(2026, 11, 1), D(2026, 12, 1)),
    ("last_month", at(2026, 1, 15), D(2025, 12, 1), D(2026, 1, 1)),
    ("last_3_months", MID, D(2026, 9, 1), D(2026, 12, 1)),
    ("last_3_months", MONTH_END, D(2026, 1, 1), D(2026, 4, 1)),
    ("last_12_months", LEAP, D(2023, 2, 1), D(2024, 2, 1)),
    ("this_quarter", MID, D(2026, 10, 1), D(2026, 12, 3)),
    ("this_quarter", LEAP, D(2024, 1, 1), D(2024, 3, 1)),
    ("last_quarter", MID, D(2026, 7, 1), D(2026, 10, 1)),
    ("last_2_quarters", at(2026, 2, 10), D(2025, 7, 1), D(2026, 1, 1)),
    ("this_year", YEAR_END, D(2026, 1, 1), D(2027, 1, 1)),
    ("last_year", MID, D(2025, 1, 1), D(2026, 1, 1)),
    ("last_5_years", MID, D(2021, 1, 1), D(2026, 1, 1)),
    ("today", LATE, D(2026, 11, 30), D(2026, 12, 1)),
    ("all_time", MID, None, None),
]


@pytest.mark.parametrize("keyword, now, start, end", CASES, ids=[f"{k}@{n:%Y-%m-%d}" for k, n, *_ in CASES])
def test_resolve_range(keyword, now, start, end):
    assert resolve_range(keyword, now) == (start, end)


def test_timezone_of_now_decides_today():
    utc_late = dt.datetime(2026, 11, 30, 17, 0, tzinfo=dt.timezone.utc)  # 01:00 on Dec 1 in UTC+8
    assert resolve_range("today", utc_late.astimezone(TZ)) == (D(2026, 12, 1), D(2026, 12, 2))
    assert resolve_range("today", utc_late) == (D(2026, 11, 30), D(2026, 12, 1))


@pytest.mark.parametrize("keyword", ["since_forever", "last_0_days", "last_-1_days", "last_3_fortnights", "last_days", "last_10001_days", ""])
def test_unknown_keywords(keyword):
    with pytest.raises(UnknownRange):
        resolve_range(keyword, MID)


@pytest.mark.parametrize(
    "grain, start, end, expected",
    [
        ("day", D(2026, 11, 1), D(2026, 12, 1), 30),
        ("week", D(2026, 11, 30), D(2026, 12, 7), 1),
        ("week", D(2026, 11, 29), D(2026, 12, 7), 2),  # Sunday starts a partial week
        ("month", D(2026, 9, 1), D(2026, 12, 1), 3),
        ("month", D(2026, 9, 15), D(2026, 10, 2), 2),
        ("quarter", D(2026, 1, 1), D(2027, 1, 1), 4),
        ("year", D(2021, 1, 1), D(2026, 1, 1), 5),
        ("year", D(2021, 6, 1), D(2021, 6, 2), 1),
    ],
)
def test_bucket_count(grain, start, end, expected):
    assert bucket_count(grain, start, end) == expected
