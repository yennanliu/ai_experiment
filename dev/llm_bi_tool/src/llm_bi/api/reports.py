"""Reports: CRUD, versions, diff, data and CSV (tech design §7, §9)."""

from __future__ import annotations

import csv
import io
import re

from fastapi import APIRouter, Depends, Query, Response

from llm_bi.api.errors import ApiError
from llm_bi.api.models import CreateReportRequest, RestoreRequest, UpdateReportRequest, dump
from llm_bi.api.services import Services, services_dep
from llm_bi.query_service import QueryFailed, effective_spec  # noqa: F401 - re-exported
from llm_bi.semantic.validator import ValidationFailed, validate

router = APIRouter(prefix="/api/reports")


def _prefixed(error: dict, prefix: str) -> dict:
    return {**error, "path": f"{prefix}.{error['path']}" if error.get("path") else prefix}


def _check_charts(charts: list[dict], prefix: str, s: Services) -> None:
    """Every chart's query spec must validate, and chart ids must be unique; all errors at once."""
    s.source.refresh_if_changed()
    errors, seen = [], set()
    for i, chart in enumerate(charts):
        if chart["id"] in seen:
            errors.append({"stage": "validate", "code": "invalid_shape", "message": f"Chart id {chart['id']} is used twice.",
                           "suggestions": [], "path": f"{prefix}[{i}].id"})
        seen.add(chart["id"])
        try:
            validate(chart["query_spec"], s.source.model, s.now())
        except ValidationFailed as exc:
            errors += [_prefixed(e.to_dict(), f"{prefix}[{i}].query_spec") for e in exc.errors]
    if errors:
        raise ApiError(400, errors)


@router.get("", summary="List active reports (or deleted ones), most recently updated first")
def list_reports(deleted: bool = False, s: Services = Depends(services_dep)) -> dict:
    return s.store.list(deleted=deleted)


@router.post("", status_code=201, summary="Create a report (version 1)")
def create_report(body: CreateReportRequest, s: Services = Depends(services_dep)) -> dict:
    data = dump(body)
    charts = data.get("charts", [])
    _check_charts(charts, "charts", s)
    return s.store.create(body.name, description=data.get("description"), charts=charts,
                          source=body.source, prompt=body.prompt)


@router.get("/{report_id}", summary="Current version of a report")
def get_report(report_id: int, s: Services = Depends(services_dep)) -> dict:
    return s.store.get(report_id)


@router.put("/{report_id}", summary="Save a new version (append-only)")
def update_report(report_id: int, body: UpdateReportRequest, s: Services = Depends(services_dep)) -> dict:
    doc = dump(body.doc)
    _check_charts(doc["charts"], "doc.charts", s)
    return s.store.save(report_id, body.base_version, doc, source=body.source, prompt=body.prompt)


@router.delete("/{report_id}", summary="Soft delete")
def delete_report(report_id: int, s: Services = Depends(services_dep)) -> dict:
    return s.store.delete(report_id)


@router.post("/{report_id}/undelete", summary="Restore a deleted report")
def undelete_report(report_id: int, s: Services = Depends(services_dep)) -> dict:
    return s.store.undelete(report_id)


@router.get("/{report_id}/data", summary="Run every chart; per-chart result or error")
def report_data(report_id: int, version: int | None = None, s: Services = Depends(services_dep)) -> dict:
    report = s.store.get(report_id, version=version)
    charts = []
    for chart in report["doc"]["charts"]:
        try:
            charts.append({"chart_id": chart["id"], "result": s.query_service.run_chart(chart)})
        except QueryFailed as exc:
            body = exc.to_dict()
            body["errors"] = [_prefixed(e, "query_spec") for e in body["errors"]]
            charts.append({"chart_id": chart["id"], "error": body})
    return {"report_id": report_id, "version": report["version"], "charts": charts}


@router.get("/{report_id}/versions", summary="Version history, newest first")
def versions(report_id: int, s: Services = Depends(services_dep)) -> dict:
    return s.store.versions(report_id)


@router.get("/{report_id}/versions/{version}", summary="One version's document")
def get_version(report_id: int, version: int, s: Services = Depends(services_dep)) -> dict:
    return s.store.get(report_id, version=version)


@router.post("/{report_id}/versions/{version}/restore", summary="Copy an old version into a new current version")
def restore(report_id: int, version: int, body: RestoreRequest, s: Services = Depends(services_dep)) -> dict:
    return s.store.restore(report_id, version=version, base_version=body.base_version)


@router.get("/{report_id}/diff", summary="Readable diff of two versions")
def diff(report_id: int, from_: int = Query(alias="from"), to: int = Query(), s: Services = Depends(services_dep)) -> dict:
    return s.store.diff(report_id, from_, to)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "report"


@router.get("/{report_id}/charts/{chart_id}/csv", summary="Download one chart's result (current version) as CSV",
            response_class=Response, responses={200: {"content": {"text/csv": {}}}})
def chart_csv(report_id: int, chart_id: str, s: Services = Depends(services_dep)) -> Response:
    report, chart = s.store.chart(report_id, chart_id)
    result = s.query_service.run_chart(chart)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([c["label"] for c in result["columns"]])
    writer.writerows(["" if v is None else v for v in row] for row in result["rows"])
    filename = f"{_slug(report['name'])}-{chart_id}.csv"
    return Response(out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
