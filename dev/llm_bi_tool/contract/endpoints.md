# API Contract v1

The agreement between backend and frontend (doc/plan.md §3–4). Machine-readable source: `endpoints.json`; this file is generated from it plus the conventions below.

## Conventions

- JSON everywhere (UTF-8), except the CSV download. Times are ISO 8601 with offset; dates are `YYYY-MM-DD`; date ranges are `[start, end)` (end exclusive).
- **Errors** always use `schemas/error.json`: `{"status": "rejected" | "error", "errors": [{stage, code, message, suggestions, path}]}`. All errors found are returned, not only the first. HTTP status comes from the code (`error_codes.json`): 400 validation, 404 not found, 409 conflict, 422 malformed request, 5xx failures.
- **Warnings** (`code` in `error_codes.json` with `kind: warning`) are inside a successful `query_result`; they never change the HTTP status.
- **NULL is not zero**: a missing number is `null` in `rows`.
- **Nothing is saved by `/api/chat`.** Saving is always `POST /api/reports` or `PUT /api/reports/{report_id}`.
- **Optimistic locking:** writes that change a report carry `base_version`; a stale one gets `409 version_conflict`.
- Examples: `examples/<endpoint id>/<case>.json` = `{request: {method, path, query?, body?}, status, response, note?, body_valid?}`. The frontend's mock API serves these; the backend's API tests reproduce them.
- "validation codes" below = every code with stage `validate` in `error_codes.json` (`invalid_shape`, `unknown_metric`, `unknown_dimension`, `metric_unavailable`, `too_many_dimensions`, `incompatible_metrics`, `no_join_path`, `fanout_join`, `unknown_filter_field`, `bad_filter_values`, `op_not_allowed_for_type`, `bad_value_type`, `unknown_value`, `no_time_column`, `unknown_time_range`, `invalid_time_range`, `too_many_points`, `sort_field_not_selected`, `transform_invalid`, `transform_needs_time`).

## Endpoints

### `GET /api/health`

Liveness check.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/health.json` |
| Errors | — |
| Examples | `examples/get_health/` |

### `POST /api/query`

Run a query spec directly (no LLM).

| | |
|---|---|
| Request body | `schemas/query_request.json` |
| Success | `200` `schemas/query_result.json` |
| Errors | `malformed_request` (422), `compile_error` (500), `guard_multiple_statements` (500), `guard_not_select` (500), `guard_forbidden` (500), `guard_missing_limit` (500), `guard_unknown_table` (500), `guard_forbidden_function` (500), `guard_explain_failed` (500), `query_timeout` (504), `execution_error` (500), validation codes (400) |
| Examples | `examples/post_query/` |

### `GET /api/metrics`

Metric and dimension catalog, including unavailable items and why.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/metric_catalog.json` |
| Errors | — |
| Examples | `examples/get_metrics/` |

### `GET /api/schema`

Introspected data-source schema.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/schema_info.json` |
| Errors | — |
| Examples | `examples/get_schema/` |

### `GET /api/reports`

List active reports, most recently updated first.

| | |
|---|---|
| Query | `deleted`: true → list deleted reports (trash) instead |
| Request body | — |
| Success | `200` `schemas/reports_list.json` |
| Errors | — |
| Examples | `examples/get_reports/` |

### `POST /api/reports`

Create a report (version 1). Chart specs are validated.

| | |
|---|---|
| Request body | `schemas/report_create_request.json` |
| Success | `201` `schemas/report.json` |
| Errors | `malformed_request` (422), `name_taken` (409), validation codes (400) |
| Examples | `examples/post_reports/` |

### `GET /api/reports/{report_id}`

Current version of a report.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/report.json` |
| Errors | `report_not_found` (404) |
| Examples | `examples/get_report/` |

### `PUT /api/reports/{report_id}`

Save a new version (append-only).

| | |
|---|---|
| Request body | `schemas/report_update_request.json` |
| Success | `200` `schemas/report.json` |
| Errors | `malformed_request` (422), `report_not_found` (404), `version_conflict` (409), `name_taken` (409), validation codes (400) |
| Examples | `examples/put_report/` |

### `DELETE /api/reports/{report_id}`

Soft delete.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/delete_response.json` |
| Errors | `report_not_found` (404) |
| Examples | `examples/delete_report/` |

### `POST /api/reports/{report_id}/undelete`

Restore a deleted report.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/report.json` |
| Errors | `report_not_found` (404), `name_taken` (409) |
| Examples | `examples/post_report_undelete/` |

### `GET /api/reports/{report_id}/data`

Run every chart; per-chart result or error.

| | |
|---|---|
| Query | `version`: optional; default current |
| Request body | — |
| Success | `200` `schemas/report_data.json` |
| Errors | `report_not_found` (404), `version_not_found` (404) |
| Examples | `examples/get_report_data/` |

### `GET /api/reports/{report_id}/versions`

Version history, newest first.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/versions_list.json` |
| Errors | `report_not_found` (404) |
| Examples | `examples/get_report_versions/` |

### `GET /api/reports/{report_id}/versions/{version}`

One version's document.

| | |
|---|---|
| Request body | — |
| Success | `200` `schemas/report.json` |
| Errors | `report_not_found` (404), `version_not_found` (404) |
| Examples | `examples/get_report_version/` |

### `POST /api/reports/{report_id}/versions/{version}/restore`

Copy an old version into a new current version.

| | |
|---|---|
| Request body | `schemas/restore_request.json` |
| Success | `200` `schemas/report.json` |
| Errors | `malformed_request` (422), `report_not_found` (404), `version_not_found` (404), `version_conflict` (409) |
| Examples | `examples/post_report_version_restore/` |

### `GET /api/reports/{report_id}/diff`

Readable diff of two versions.

| | |
|---|---|
| Query | `from`: version number (required); `to`: version number (required) |
| Request body | — |
| Success | `200` `schemas/diff.json` |
| Errors | `malformed_request` (422), `report_not_found` (404), `version_not_found` (404) |
| Examples | `examples/get_report_diff/` |

### `GET /api/reports/{report_id}/charts/{chart_id}/csv`

Download one chart's result of the current version as CSV (header row = column labels).

| | |
|---|---|
| Request body | — |
| Success | `200` `text/csv` |
| Errors | `report_not_found` (404), `chart_not_found` (404), `compile_error` (500), `guard_multiple_statements` (500), `guard_not_select` (500), `guard_forbidden` (500), `guard_missing_limit` (500), `guard_unknown_table` (500), `guard_forbidden_function` (500), `guard_explain_failed` (500), `query_timeout` (504), `execution_error` (500), validation codes (400) |
| Examples | `examples/get_chart_csv/` |

### `POST /api/chat`

Natural-language request → intent + preview/answer/clarification/confirm. Never saves anything.

| | |
|---|---|
| Request body | `schemas/chat_request.json` |
| Success | `200` `schemas/chat_response.json` |
| Errors | `malformed_request` (422), `report_not_found` (404), `llm_unavailable` (503), `llm_invalid_output` (502), validation codes (400) |
| Examples | `examples/post_chat/` |
