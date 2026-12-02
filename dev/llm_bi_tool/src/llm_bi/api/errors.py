"""Map every failure to contract/schemas/error.json with the HTTP status from error_codes.json."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_bi.nl.llm_client import LLMError
from llm_bi.query_service import QueryFailed
from llm_bi.store.reports import StoreError

STORE_STATUS = {
    "report_not_found": 404,
    "version_not_found": 404,
    "chart_not_found": 404,
    "version_conflict": 409,
    "name_taken": 409,
}


class ApiError(Exception):
    def __init__(self, http_status: int, errors: list[dict]):
        super().__init__(errors[0]["message"])
        self.http_status = http_status
        self.errors = errors


def error_body(http_status: int, errors: list[dict]) -> dict:
    return {"status": "rejected" if http_status < 500 else "error", "errors": errors}


def _json(http_status: int, errors: list[dict]) -> JSONResponse:
    return JSONResponse(error_body(http_status, errors), status_code=http_status)


def _loc(loc) -> str | None:
    parts = [p for p in loc if p not in ("body", "query", "path")]
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or None


def install(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def malformed(_: Request, exc: RequestValidationError):
        errors = [
            {"stage": "request", "code": "malformed_request", "message": e.get("msg") or "Malformed request.",
             "suggestions": [], "path": _loc(e.get("loc", ()))}
            for e in exc.errors()
        ] or [{"stage": "request", "code": "malformed_request", "message": "Malformed request.", "suggestions": [], "path": None}]
        return _json(422, errors)

    @app.exception_handler(StoreError)
    async def store(_: Request, exc: StoreError):
        return _json(STORE_STATUS.get(exc.code, 500), [exc.to_dict()])

    @app.exception_handler(QueryFailed)
    async def query(_: Request, exc: QueryFailed):
        return _json(exc.http_status, exc.errors)

    @app.exception_handler(LLMError)
    async def llm(_: Request, exc: LLMError):
        return JSONResponse(exc.to_dict(), status_code=exc.http_status)

    @app.exception_handler(ApiError)
    async def api(_: Request, exc: ApiError):
        return _json(exc.http_status, exc.errors)
