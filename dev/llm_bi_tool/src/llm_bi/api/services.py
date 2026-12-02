"""The objects routes need, built once per app from Settings (lazily: health needs none of them)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Request

from llm_bi.nl.llm_client import LLMClient, make_client
from llm_bi.nl.orchestrator import Orchestrator
from llm_bi.query_service import QueryService
from llm_bi.semantic import load_model
from llm_bi.settings import Settings
from llm_bi.sql.executor import DataSource
from llm_bi.store.db import connect
from llm_bi.store.migrate import migrate
from llm_bi.store.query_log import QueryLog
from llm_bi.store.reports import ReportStore

_lock = threading.Lock()


@dataclass
class Services:
    source: DataSource
    store: ReportStore
    query_log: QueryLog
    query_service: QueryService
    now: Callable[[], datetime]
    orchestrator: Orchestrator


def _model_content(settings: Settings) -> str:
    path = settings.semantic_dir
    files = [path] if path.is_file() else sorted(path.glob("*.yaml"))
    return "\n".join(f"# --- {f.name}\n{f.read_text(encoding='utf-8')}" for f in files)


def build(settings: Settings, now: Callable[[], datetime] | None = None, llm: LLMClient | None = None) -> Services:
    tz = ZoneInfo(settings.tz)
    now = now or (lambda: datetime.now(tz))
    model = load_model(settings.semantic_dir)
    source = DataSource(settings.data_db_path, model, strict=settings.strict_schema)
    conn = connect(settings.app_db_path)
    migrate(conn)
    store = ReportStore(conn, model_hash=model.hash, now=now)
    store.register_model(model.hash, model.version, _model_content(settings))
    log = QueryLog(conn, now=now)
    queries = QueryService(source, now=now, log=log)
    llm = llm or make_client(settings.llm_provider, settings.llm_model, settings.llm_api_key)
    return Services(source, store, log, queries, now, Orchestrator(source, store, queries, llm, now))


def get_services(app: FastAPI) -> Services:
    services = getattr(app.state, "services", None)
    if services is None:
        with _lock:
            services = getattr(app.state, "services", None)
            if services is None:
                services = build(app.state.settings, app.state.now, getattr(app.state, "llm", None))
                app.state.services = services
    return services


def services_dep(request: Request) -> Services:
    return get_services(request.app)
