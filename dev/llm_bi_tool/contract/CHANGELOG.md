# Contract changelog

Rules (doc/plan.md §4): one commit touching only `contract/` per change; additive changes by either track; breaking changes need the other track's acknowledgement here before merging.

## v1 — 2026-12-02

Initial contract (stage C0): 17 endpoints, 24 schemas, error and warning codes, examples for every endpoint including empty, warning, truncated, one-failing-chart, version-conflict, model-changed, clarify, unsupported and delete-confirm cases.

- Backend: accepted (C0 author).
- Frontend: accepted as is (F0–F7, PRs #39–#51). No changes requested; extra test scenarios are built in the FE tests, not added here.
