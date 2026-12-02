"""FastAPI application: JSON API under /api, frontend files at /."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from llm_bi import __version__
from llm_bi.api import chat, errors, query, reports
from llm_bi.settings import Settings


def create_app(settings: Settings | None = None, now: Callable[[], datetime] | None = None, llm=None) -> FastAPI:
    """Build the app. Data source, model and app.db open on the first API call (see api/services.py)."""
    settings = settings or Settings.from_env()
    app = FastAPI(title="LLM BI Tool", version=__version__)
    app.state.settings = settings
    app.state.now = now
    app.state.llm = llm  # None: built from settings (LLM_PROVIDER) on first use
    errors.install(app)
    app.include_router(query.router)
    app.include_router(reports.router)
    app.include_router(chat.router)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    # Mounted last so /api routes take precedence. The frontend track owns static/.
    if settings.static_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.static_dir, html=True), name="static")
    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn --factory llm_bi.main:app_factory`."""
    return create_app()
