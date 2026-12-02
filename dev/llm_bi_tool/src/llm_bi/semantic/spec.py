"""Query spec shape (stage 1 of validation; matches contract/schemas/query_spec.json)."""

from __future__ import annotations

from datetime import date
from typing import ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

Identifier = Field(pattern=r"^[a-z][a-z0-9_]*$")
Grain = Literal["day", "week", "month", "quarter", "year"]
Op = Literal["=", "!=", "in", "not_in", ">", ">=", "<", "<=", "between", "is_null", "is_not_null"]
TransformType = Literal["period_over_period", "pct_of_total"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DateRange(_Strict):
    start: date
    end: date


class TimeSpec(_Strict):
    grain: Grain | None = None
    range: str | DateRange | None = None


class FilterSpec(_Strict):
    field: str = Identifier
    op: Op
    values: list[str | int | float] = []


class SortSpec(_Strict):
    field: str = Identifier
    dir: Literal["asc", "desc"] = "asc"


class TransformSpec(_Strict):
    type: TransformType
    metric: str = Identifier


class QuerySpec(_Strict):
    OPS: ClassVar[tuple[str, ...]] = get_args(Op)
    GRAINS: ClassVar[tuple[str, ...]] = get_args(Grain)
    TRANSFORMS: ClassVar[tuple[str, ...]] = get_args(TransformType)
    MAX_LIMIT: ClassVar[int] = 10000

    metrics: list[str] = Field(min_length=1)
    dimensions: list[str] = []
    time: TimeSpec | None = None
    filters: list[FilterSpec] = []
    sort: list[SortSpec] = []
    limit: int | None = Field(default=None, ge=1, le=10000)
    transforms: list[TransformSpec] = []
