"""Request bodies (contract/schemas/*_request.json). Shape errors here → 422 malformed_request.

Query specs are passed through as plain objects: their meaning (and shape) is
checked by the semantic validator, which reports 400 with precise paths.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ChartId = Field(pattern=r"^c_[a-z0-9]{4,}$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VizSpec(_Strict):
    type: Literal["line", "bar", "pie", "table", "kpi"]
    x: str | None = None
    y: list[str] | None = None
    series: str | None = None
    stacked: bool | None = None
    compare: Literal["period_over_period"] | None = None


class Chart(_Strict):
    id: str = ChartId
    title: str = Field(min_length=1)
    query_spec: dict[str, Any]
    viz_spec: VizSpec


class ReportDoc(_Strict):
    spec_format: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    charts: list[Chart]


class QueryRequest(_Strict):
    spec: dict[str, Any]


class CreateReportRequest(_Strict):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    charts: list[Chart] = []
    source: Literal["ui", "nl"] = "ui"
    prompt: str | None = None


class UpdateReportRequest(_Strict):
    base_version: int = Field(ge=1)
    doc: ReportDoc
    source: Literal["ui", "nl"]
    prompt: str | None = None


class RestoreRequest(_Strict):
    base_version: int = Field(ge=1)


def dump(model: BaseModel) -> dict:
    """As sent: optional fields the client left out stay out of the stored document."""
    return model.model_dump(exclude_unset=True)
