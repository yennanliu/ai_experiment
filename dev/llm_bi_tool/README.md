# LLM BI Tool

See [`doc/spec.md`](doc/spec.md).

## Backend quick start

```bash
cd dev/llm_bi_tool
uv sync                                         # Python 3.12 + deps
uv run python scripts/seed_sample_db.py         # data/data.db (deterministic)
uv run uvicorn --factory llm_bi.main:app_factory --reload
uv run pytest                                   # all offline tests
```

Configuration: copy `.env.example` to `.env` (the app reads environment variables; `uv run --env-file .env ...` loads the file).

Demo: `uv run --env-file .env python scripts/demo_reports.py --project /tmp/llm-bi-demo --serve` builds 10 reports through the real chat API in a fresh project folder (its own data.db and app.db), writes `results.md` there, and keeps the server running. CI: `.github/workflows/llm-bi-tool-backend.yml`.

## Backend

FastAPI + SQLite. The LLM never writes SQL: it turns a request into a **query spec**
(metrics, dimensions, time, filters, sort, limit, transforms), and deterministic code
does the rest.

```
/api/chat ─ nl/orchestrator ─ LLM (Action JSON, one repair try)
                │
/api/query ─────┴─ query_service: validate → compile → guard → execute → checks → query log
                     semantic/      sql/compiler  sql/guard  sql/executor  checks.py
                                    sql/transforms
/api/reports ── store/ (app.db: reports, append-only versions, diff, query log)
```

| Layer | Where | What it guarantees |
|---|---|---|
| Semantic model | `semantic/*.yaml`, `src/llm_bi/semantic/` | Metrics, dimensions and joins are defined once; checked against the data DB at start-up and when the file changes. Optional `label:` sets the display name. |
| Validator | `semantic/validator.py` | Every spec error has a code, a path and suggestions (`contract/error_codes.json`); relative dates resolve in `TZ`. |
| Compiler | `sql/compiler.py`, `sql/transforms.py` | One SELECT built with sqlglot; user values are bound parameters; metric filters sit inside the aggregate; no fan-out joins. |
| Guard | `sql/guard.py` | Two independent layers: a parse check (one SELECT, LIMIT, known tables, allow-listed functions) and a SQLite authorizer. Read-only connection, timeout, row cap. |
| Checks | `checks.py` | Warnings for empty, truncated, missing values, shares over 100%, duplicate groups, and groups that don't add up to the total. |
| Store | `store/` | Reports are never overwritten: every save is a new version (optimistic locking on `base_version`); restore and undelete; old spec formats are upgraded on save. |

**Transforms.** `period_over_period` adds `<metric>_pop_change` (vs the bucket exactly one
grain earlier, read even when it lies before the range start; the first period, gaps and a
zero previous value give `null`). `pct_of_total` adds `<metric>_pct_of_total` (share of the
time bucket, or of all rows without a grain; sums to 100%). A KPI chart with
`viz_spec.compare = "period_over_period"` gets the change column automatically.

**API.** The contract in [`contract/`](contract/) is the source of truth (OpenAPI +
examples, replayed by `tests/api/test_contract_examples.py`). Live docs: `/docs`.

| Method | Path | |
|---|---|---|
| POST | `/api/chat` | Natural-language request → preview / answer / clarification |
| POST | `/api/query` | Run a query spec directly (no LLM) |
| GET | `/api/metrics`, `/api/schema` | Catalog and data-source schema |
| GET, POST | `/api/reports` | List (`?deleted=true`), create |
| GET, PUT, DELETE | `/api/reports/{id}` | Current version, save new version, soft delete |
| POST | `/api/reports/{id}/undelete` | |
| GET | `/api/reports/{id}/data` | Every chart's result or error (`?version=`) |
| GET | `/api/reports/{id}/versions[/{v}]`, `/diff?from=&to=` | History and readable diff |
| POST | `/api/reports/{id}/versions/{v}/restore` | |
| GET | `/api/reports/{id}/charts/{chart_id}/csv` | |

**Tests.**

```bash
uv run pytest                      # offline: unit, integration, API, contract (FakeClient for the LLM)
uv run pytest tests/contract       # contract examples are valid against the OpenAPI schema
LLM_API_KEY=... uv run pytest -m llm tests/golden   # real LLM on tests/golden/nl_cases.yaml → doc/golden_results.md
```

Correctness is pinned by hand-computed values on a small fixture DB (`tests/fixtures/`),
a reference evaluator in plain Python checked against 500 random specs, compiler SQL
snapshots (`UPDATE_SNAPSHOTS=1` to regenerate), a guard deny-list corpus, and a
latency test (`/api/query` p95 < 500 ms on the sample DB). CI gates coverage at 90%
overall, 95% for `semantic/` and `sql/`, and 90% for `store/`, `api/` and `nl/`.
