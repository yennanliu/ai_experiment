# Contract changelog

Rules: [`doc/plan.md`](../doc/plan.md) §4. One commit touching only `contract/` per change; breaking changes need the other agent's acknowledgement here before merging.

## v1 — 2026-12-02 (C0)

Initial contract: 16 endpoints (tech design §9), 22 schemas, 62 examples, error and warning codes.

Decisions worth reviewing:
- Example files hold `{description, request, response}` so the frontend mock router can match requests (see `endpoints.md`). `endpoints.json` is the machine-readable endpoint list.
- `POST /api/query` body is `{query_spec, viz_spec?}`.
- `report.json` = summary fields + `version` (version_meta) + `doc`; returned by create, get, put, get-version and restore.
- `409 version_conflict` carries `details.current_version`.
- `POST /api/chat` never saves. A preview carries `target {report_id, base_version, name}` + the full proposed `doc`; the client saves with `POST /api/reports` (no report_id) or `PUT /api/reports/{id}`.
- KPI period-over-period comes back as `query_result.comparison.previous`; the client computes change %.
- Warning codes live in `error_codes.json` → `warnings` (stage `check`).

Acceptance:
- [x] Frontend agent — 2026-12-02
- [ ] Backend agent
