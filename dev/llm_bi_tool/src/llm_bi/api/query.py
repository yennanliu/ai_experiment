"""POST /api/query, GET /api/metrics, GET /api/schema."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from llm_bi.api.models import QueryRequest
from llm_bi.api.services import Services, services_dep
from llm_bi.query_service import metric_definition
from llm_bi.semantic import introspect

router = APIRouter(prefix="/api")


@router.post("/query", summary="Run a query spec directly (no LLM)")
def run_query(body: QueryRequest, s: Services = Depends(services_dep)) -> dict:
    return s.query_service.run(body.spec)


@router.get("/metrics", summary="Metric and dimension catalog, including unavailable items")
def metrics(s: Services = Depends(services_dep)) -> dict:
    s.source.refresh_if_changed()
    model = s.source.model
    return {
        "model_version": model.version,
        "model_hash": model.hash,
        "metrics": [
            {**metric_definition(model, m.name), "table": m.table, "type": m.kind, "format": m.format,
             "aliases": list(m.aliases), "available": model.is_available("metric", m.name),
             "unavailable_reason": model.unavailable_reason("metric", m.name)}
            for m in model.metrics.values()
        ],
        "dimensions": [
            {"name": d.name, "description": d.description, "sql": d.sql, "table": d.table, "type": d.type or "string",
             "values": d.values, "available": model.is_available("dimension", d.name),
             "unavailable_reason": model.unavailable_reason("dimension", d.name)}
            for d in model.dimensions.values()
        ],
    }


@router.get("/schema", summary="Introspected data-source schema")
def schema(s: Services = Depends(services_dep)) -> dict:
    s.source.refresh_if_changed()
    tables = introspect(s.source.conn)
    return {"tables": [
        {"name": name, "columns": [{"name": c, "type": t} for c, t in cols.items()]}
        for name, cols in sorted(tables.items())
    ]}
