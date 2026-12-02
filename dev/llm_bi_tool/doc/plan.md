# LLM BI Tool — Implementation Plan (overview)

> Companion to [`spec.md`](spec.md), [`prd.md`](prd.md) and [`tech_design.md`](tech_design.md). Last updated: 2026-12-02
>
> | Doc | For |
> |---|---|
> | `plan.md` (this file) | Everyone: TDD rules, the shared API contract, coordination, joint stages, overall acceptance |
> | [`plan_backend.md`](plan_backend.md) | Backend agent: stages B0–B8 |
> | [`plan_frontend.md`](plan_frontend.md) | Frontend agent: stages F0–F7 |

## 1. How the work is split

Two agents work **in parallel**, one per track. They never wait on each other because both code against a **contract** (JSON Schemas + example responses) agreed in Stage C0, before the split.

```mermaid
flowchart LR
    C0["C0 Contract<br/>(joint, first)"] --> B0
    C0 --> F0
    subgraph Backend
      B0["B0 Setup"] --> B1["B1 Semantic layer"] --> B2["B2 Validator"] --> B3["B3 Compiler"] --> B4["B4 Guard + executor + checks"]
      B0 --> B5["B5 Store + versions"]
      B4 --> B6["B6 HTTP API"]
      B5 --> B6
      B6 --> B7["B7 NL layer"] --> B8["B8 Transforms, CSV, polish"]
    end
    subgraph Frontend
      F0["F0 Setup + mock API"] --> F1["F1 Shell + API client"] --> F2["F2 Charts"] --> F3["F3 Report view"] --> F4["F4 Report editing"] --> F5["F5 Version history"]
      F3 --> F6["F6 Chat panel"]
      F1 --> F7["F7 Metric catalog, CSV, polish"]
    end
    B8 --> I1["I1 Integration<br/>(joint, last)"]
    F5 --> I1
    F6 --> I1
    F7 --> I1
```

| Ownership | Backend agent | Frontend agent | Both (via the contract rules, §4) |
|---|---|---|---|
| Paths | `src/`, `semantic/`, `scripts/`, `tests/unit/`, `tests/integration/`, `tests/api/`, `tests/golden/`, `pyproject.toml` | `static/`, `tests/frontend/` | `contract/`, `doc/` |

Each agent works on its own branch (or git worktree) per stage and never edits the other track's paths.

## 2. TDD: tests first, always

> **Rule: no production code without a failing test that needs it.**

Every task, in both tracks, follows **Red → Green → Refactor**:

1. **Red.** Write the test(s) for the next small behaviour. Run them and **confirm they fail for the expected reason** (assertion failure or missing function, not a typo or import error in the test).
2. **Green.** Write the smallest code that makes them pass. Run the full suite for that layer.
3. **Refactor.** Clean up with all tests green. No behaviour change in this step.

Practical rules:

- **Commit order shows it.** In each stage branch, the test commit (`test: …`) comes before the implementation commit (`feat: …`) for the same behaviour. Reviewers check this.
- **Bugs start with a test.** Every bug fix begins with a test that reproduces it and fails.
- **Acceptance criteria are tests.** Each stage's acceptance list (in the track plans) is written as tests *at the start of the stage*, before any implementation. The stage is done when they pass.
- **No skipped tests on main.** `xfail`/`skip` only with a linked issue and only outside `semantic/` and `sql/`.
- **The contract is tested too.** Backend tests assert responses match `contract/schemas`; frontend tests run against `contract/examples`.

## 3. Stage C0 — Contract (joint, before the split)

**Goal:** fix the shape of every API request and response so both tracks can start.

**Build (test first):**

1. `tests/contract/test_contract.py` — validates every file in `contract/examples/` against its schema in `contract/schemas/`, and checks every endpoint in `contract/endpoints.md` has at least one success and one error example. Write it first; it fails because the folders are empty.
2. `contract/`:

```
contract/
├── endpoints.md              # method, path, request schema, response schema, error codes per endpoint (from tech design §9)
├── error_codes.json          # every error code (tech design §3.6, tech design §8) with stage + default message
├── CHANGELOG.md              # every change after C0, dated, with who must update what
├── schemas/                  # JSON Schema (draft 2020-12)
│   ├── query_spec.json       # tech design §3.4
│   ├── viz_spec.json         # type: line|bar|pie|table|kpi, x, y[], series, options
│   ├── report_doc.json       # tech design §7
│   ├── query_result.json     # columns, rows, interpretation, sql, warnings[], as_of, row_count, truncated
│   ├── error.json            # status, stage, code, message, suggestions[]
│   ├── report_summary.json   # id, name, current_version, updated_at, deleted_at
│   ├── version_meta.json     # version, parent_version, source, prompt, change_summary, created_at, model_changed
│   ├── diff.json             # list of {kind: chart_added|chart_removed|chart_moved|chart_changed|renamed, chart_id, detail}
│   ├── report_data.json      # per chart: {chart_id, result} | {chart_id, error}
│   ├── metric_catalog.json   # metrics[], dimensions[] with description, sql, available, unavailable_reason
│   └── chat_response.json    # action{intent,…}, preview?, clarification?{question, options[]}, suggestions?, error?
└── examples/                 # one folder per endpoint, one file per case
    ├── post_query/ok_monthly_revenue_by_region.json, ok_empty.json, ok_with_warnings.json, err_unknown_metric.json, …
    ├── get_reports_id_data/ok_one_chart_failing.json, …
    ├── post_chat/create_chart_preview.json, clarify.json, unsupported.json, delete_needs_confirm.json, …
    └── …
```

**Acceptance:**
- [ ] Every endpoint in tech design §9 is in `endpoints.md` with request/response schemas and error codes.
- [ ] `uv run pytest tests/contract` passes; each endpoint has ≥ 1 success and ≥ 1 error example.
- [ ] Examples cover the UI's awkward cases: empty result, warnings, truncated result, one failing chart in a report, version conflict (`409`), clarify with options, unsupported with suggestions, model-changed note.
- [ ] Both agents have read and accepted the contract (noted in `CHANGELOG.md` as `v1`).

## 4. Contract change rules (after C0)

- A change goes in **one commit touching only `contract/`**: schema + examples + a `CHANGELOG.md` entry (date, what changed, which side must update).
- Additive changes (new optional field, new example, new error code) can be made by either agent.
- Breaking changes (rename, remove, change type) need the other agent's acknowledgement in `CHANGELOG.md` before merging.
- After pulling a contract change, each agent runs its contract tests first (backend: `tests/api`; frontend: `tests/frontend`).

## 5. Stage I1 — Integration (joint, last)

**Goal:** frontend and backend run together with no mocks.

**Build (test first):** `tests/e2e/` — Playwright for Node tests (`@playwright/test`, in `tests/e2e/`, own `package.json`) against the real app (`uvicorn` on the seeded sample DB) with a **scripted fake LLM** (`LLM_PROVIDER=fake`, responses from `tests/e2e/llm_script.yaml`) so runs are deterministic. One opt-in run with the real LLM.

| Scenario | Checks |
|---|---|
| Ask a metric question | Number shown matches a hand-computed value from the sample DB; SQL and interpretation visible |
| Create a report by chat | Preview → Save → report listed → reopen shows the same numbers |
| Edit by chat and UI | "make it a bar chart", rename, reorder → each creates a version |
| History | Diff between v1 and v3 is correct; restore v1 → v4 equals v1 |
| Delete and restore | Confirm dialog, report in trash, restore |
| Errors | Unknown metric → suggestions; clarify options clickable; one broken chart doesn't break the report |
| Conflict | Two tabs edit the same report → second save shows the conflict and reloads |
| LLM down | Fake LLM returns timeout → clear error; saved reports still open |

**Acceptance (= MVP accepted):**
- [ ] All `tests/e2e` scenarios pass in CI.
- [ ] Real-LLM golden set ≥ 90% (PRD §6), run once and the result recorded in `doc/`.
- [ ] p50 / p95 latency for `/api/chat` measured on the golden set and within PRD §6 targets.
- [ ] README: setup with `uv`, seeding, running, testing.
- [ ] A 5-minute demo script (`doc/demo.md`) runs end to end on a fresh clone.

## 6. Definition of done (every stage, both tracks)

- [ ] Acceptance tests were written first (visible in commit order) and now pass.
- [ ] Full suite for the track passes locally and in CI; no new skips.
- [ ] Coverage gates met (backend: `semantic/` + `sql/` ≥ 95% line / 90% branch; other backend code ≥ 85% line; frontend logic modules: every exported function has tests).
- [ ] Contract tests pass; any contract change follows §4.
- [ ] No TODOs without an issue; the stage's checklist in the track plan is ticked in the PR.
- [ ] PR description lists: what was built, how it was tested, anything deferred.

## 7. CI

One GitHub Actions workflow, jobs in parallel:

| Job | Command |
|---|---|
| `contract` | `uv run pytest tests/contract` |
| `backend` | `uv run pytest tests/unit tests/integration tests/api --cov=llm_bi --cov-fail-under=…` |
| `frontend-unit` | `node --test 'tests/frontend/unit/**/*.test.js'` |
| `frontend-ui` | `cd tests/frontend && npm ci && npx playwright install --with-deps chromium && npx playwright test` |
| `e2e` (from I1) | `cd tests/e2e && npm ci && npx playwright test` |
| `golden` (manual trigger) | `uv run pytest -m llm` |
