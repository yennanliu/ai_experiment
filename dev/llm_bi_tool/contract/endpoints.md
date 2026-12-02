# API endpoints (contract v1)

Machine-readable copy: [`endpoints.json`](endpoints.json). Schemas: [`schemas/`](schemas/). Examples: [`examples/<endpoint>/<case>.json`](examples/). Every non-2xx JSON response is [`error.json`](schemas/error.json) with a `code` from [`error_codes.json`](error_codes.json).

| Endpoint key | Method | Path | Request body | Response (2xx) | Error codes | Purpose |
|---|---|---|---|---|---|---|
| `post_chat` | POST | `/api/chat` | `chat_request.json` | `chat_response.json` | `llm_unavailable`, `llm_invalid_output`, `malformed_request` | Natural-language request → action. Never saves. |
| `post_query` | POST | `/api/query` | `query_request.json` | `query_result.json` | `invalid_shape`, `unknown_metric`, `unknown_dimension`, `metric_unavailable`, … (25 codes, see endpoints.json) | Run a query spec directly. |
| `get_metrics` | GET | `/api/metrics` | — | `metric_catalog.json` | `internal_error` | Metric & dimension catalog, incl. unavailable items and reason. |
| `get_schema` | GET | `/api/schema` | — | `schema_info.json` | `internal_error` | Introspected data-source schema. |
| `get_reports` | GET | `/api/reports` | — | `report_list.json` | `internal_error` | List active reports; ?deleted=true lists the trash. |
| `post_reports` | POST | `/api/reports` | `report_create_request.json` | `report.json` | `duplicate_report_name`, `invalid_report_doc`, `malformed_request` | Create a report (version 1). 201. |
| `get_reports_id` | GET | `/api/reports/{id}` | — | `report.json` | `report_not_found` | Current version document. |
| `put_reports_id` | PUT | `/api/reports/{id}` | `report_save_request.json` | `report.json` | `report_not_found`, `version_conflict`, `duplicate_report_name`, `invalid_report_doc`, `malformed_request` | Save a new version; 409 version_conflict if base_version is stale. |
| `delete_reports_id` | DELETE | `/api/reports/{id}` | — | `report_summary.json` | `report_not_found` | Soft delete. |
| `post_reports_id_undelete` | POST | `/api/reports/{id}/undelete` | — | `report_summary.json` | `report_not_found`, `duplicate_report_name` | Restore a deleted report. |
| `get_reports_id_data` | GET | `/api/reports/{id}/data` | — | `report_data.json` | `report_not_found` | Run every chart of the current version; per-chart result or error. |
| `get_reports_id_versions` | GET | `/api/reports/{id}/versions` | — | `version_list.json` | `report_not_found` | Version list, newest first. |
| `get_reports_id_versions_v` | GET | `/api/reports/{id}/versions/{v}` | — | `report.json` | `report_not_found`, `version_not_found` | One version's document (read-only). |
| `post_reports_id_versions_v_restore` | POST | `/api/reports/{id}/versions/{v}/restore` | — | `report.json` | `report_not_found`, `version_not_found` | Restore version v as a new version. |
| `get_reports_id_diff` | GET | `/api/reports/{id}/diff` | — | `diff.json` | `report_not_found`, `version_not_found`, `malformed_request` | Diff of two versions: ?from=&to=. |
| `get_reports_id_charts_chart_id_csv` | GET | `/api/reports/{id}/charts/{chart_id}/csv` | — | `text/csv` | `report_not_found`, `chart_not_found`, `invalid_shape`, `unknown_metric`, … (24 codes, see endpoints.json) | One chart's result as text/csv (attachment). |

## Example file format

```jsonc
{
  "description": "what this case shows",
  "request":  { "method": "GET", "path": "/api/reports/1", "query": {}, "body": null },
  "response": { "status": 200, "content_type": "application/json", "body": { … } }
}
```

- `path` is concrete (ids filled in). `query` holds query-string parameters as strings.
- A case is a **success** example if `response.status < 400`, otherwise an **error** example.
- Success bodies validate against the endpoint's response schema; error bodies against `error.json`.
- For the CSV endpoint the success `body` is the CSV text.

## Status codes

`200` ok · `201` created · `400` validation (`stage: validate`) or invalid doc · `404` unknown report/version/chart · `409` `version_conflict` (`details.current_version`) or duplicate name · `422` malformed body · `500` bug/internal · `502/503` LLM · `504` query timeout.
