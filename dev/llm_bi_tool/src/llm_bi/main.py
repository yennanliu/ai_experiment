"""FastAPI application: JSON API under /api, frontend files at /."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from llm_bi import __version__
from llm_bi.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="LLM BI Tool", version=__version__)
    app.state.settings = settings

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
