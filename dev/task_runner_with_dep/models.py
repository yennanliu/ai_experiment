"""Request and response models for the API (they also document it at /docs)."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Graph = dict[str, list[str]]


class RunRequest(BaseModel):
    start: str
    mode: Literal["all", "shortest", "count"] = "all"
    end: str | None = None

    @model_validator(mode="after")
    def end_needed(self):
        if self.mode != "all" and self.end is None:
            raise ValueError(f"mode '{self.mode}' needs an end node")
        return self


class RandomRequest(BaseModel):
    nodes: int = Field(8, ge=1, le=50)
    density: float = Field(0.3, ge=0, le=1)
    seed: int | None = None
    cycle: bool = False


class RunAllResult(BaseModel):
    ok: bool = Field(description="false if a cycle is reachable from start")
    order: list[str] | None = Field(description="run order, start first; null on a cycle")


class ShortestResult(BaseModel):
    ok: bool = Field(description="false if end cannot be reached")
    path: list[str] | None = Field(description="fewest-steps path; null if none")


class CountResult(BaseModel):
    ok: bool = Field(description="false if a cycle is reachable from start")
    count: int | None = Field(description="number of routes; null on a cycle")
    paths: list[list[str]] | None = Field(description="the first routes, in list order; null on a cycle")
    truncated: bool = Field(description="true if there are more routes than listed")
