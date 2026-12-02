# Frontend Plan (F0–F7)

> For the frontend agent. Read first: [`plan.md`](plan.md) (TDD rules, contract, definition of done) , [`prd.md`](prd.md) and [`tech_design.md`](tech_design.md).
>
> **TDD: in every stage, write the tests in "Tests first" and see them fail before writing the code in "Build".** Each stage's acceptance criteria are themselves tests.

**You own:** `static/`, `tests/frontend/`.
**You don't touch:** `src/`, `semantic/`, backend tests. Contract changes follow `plan.md` §4.

**Stack:** plain HTML + CSS + JavaScript (ES modules), **no framework** (no React/Vue/Svelte/etc.), **no SPA router, no bundler, no build step, no npm packages at runtime**. The browser loads `static/index.html`, which loads `static/js/main.js` as an ES module; views are plain functions that build DOM with `document.createElement`. The only third-party file is Chart.js, vendored at `static/vendor/chart.umd.js`.

**Tooling:** Node ≥ 20 is used **for tests only** (decision 2026-12-02). Test-only npm packages (`@playwright/test`) live in `tests/frontend/package.json` and never reach `static/`.

**Until stage I1 you never need the backend.** All tests and local development run against a **mock API** that serves `contract/examples/`.

---

## Testing approach

| Kind | What | Tool | Command |
|---|---|---|---|
| **Unit** | Pure logic modules: API client, state, formatting, chart-config building, diff rendering text, error-message mapping | Node's built-in test runner (Node ≥ 20, zero packages) | `node --test 'tests/frontend/unit/**/*.test.js'` |
| **UI** | Real browser, DOM behaviour, user flows | Playwright for Node (`@playwright/test`, dev-only) with the API mocked via `page.route()` from `contract/examples/` | `cd tests/frontend && npx playwright test` |

To keep unit tests fast and DOM-free, code is split into:
- **logic modules** (`static/js/lib/*.js`): pure functions, no `document`, no `fetch` (the API client takes `fetch` as a parameter), and
- **view modules** (`static/js/views/*.js`): build DOM from logic-module output; tested by UI tests.

`static/js/package.json` contains only `{"type": "module"}` so Node can import the same files the browser uses.

---

## F0 — Setup and mock API

**Goal:** a test harness and a way to run the UI without the backend.

**Tests first**
- `tests/frontend/unit/smoke.test.js`: imports `static/js/lib/version.js`, asserts it exports a string.
- `tests/frontend/ui/smoke.spec.js`: opens the page, title is "LLM BI", no console errors.
- `tests/frontend/ui/mock_api.spec.js`: the mock router answers each `contract/examples/<endpoint>/<case>.json` for the matching request, and an unknown request fails the test loudly.

**Build**
- `static/index.html`, `static/css/style.css`, `static/js/main.js`, `static/js/package.json`, vendored Chart.js.
- `tests/frontend/package.json` (dev-only: `@playwright/test`), `tests/frontend/playwright.config.js` (starts a static server for `static/`).
- `tests/frontend/ui/fixtures.js`: a `mockApi(page, overrides)` fixture that maps requests to contract example files (per-test overrides allowed).
- `tests/frontend/dev_server.mjs`: serves `static/` + mock API on `localhost:8001` for manual development (`node tests/frontend/dev_server.mjs`, no packages).
- CI jobs `frontend-unit`, `frontend-ui`.

**Accepted when**
- [ ] Both test commands pass locally and in CI.
- [ ] Dev server shows the page with mock data.

---

## F1 — App shell, API client, error display

**Goal:** layout and the plumbing everything else uses.

**Tests first**
- `unit/api.test.js`: `createApi(fetchFn)` builds correct method/path/body for every endpoint in `contract/endpoints.md`; parses success; turns error responses (`contract/schemas/error.json`) into a typed `ApiError` with `code`, `message`, `suggestions`; network failure → `ApiError('network')`; 409 → `ConflictError`.
- `unit/errors.test.js`: every code in `contract/error_codes.json` maps to a user message (meta-test fails if a code is missing).
- `unit/state.test.js`: tiny store: `get`, `set`, `subscribe`; current report / current chart / chat history.
- `ui/shell.spec.js`: three areas render (sidebar report list, main canvas, chat panel); report list populated from `GET /api/reports`; error toast shows the message and suggestions for an error example.

**Build:** `lib/api.js`, `lib/errors.js`, `lib/state.js`, `views/shell.js`, `views/report_list.js`, `views/toast.js`.

**Accepted when**
- [ ] Every endpoint has an API-client test; every error code has a message.
- [ ] Shell renders with mock data; error example shows a readable toast.

---

## F2 — Chart rendering

**Goal:** turn a `query_result` + `viz_spec` into a chart, KPI tile or table.

**Tests first**
- `unit/chart_config.test.js`: `toChartConfig(result, vizSpec)` for line, bar, pie, multi-series (`series` dimension), stacked bar; time labels formatted by grain; `(unknown)` group kept; NULL values → gaps, not 0; > 1,000 points → error suggesting coarser grain.
- `unit/format.test.js`: currency, percent, integer, large numbers (1.2M), NULL → "—", dates by grain.
- `unit/kpi.test.js`: value, previous, change %, direction; previous NULL or 0 → no change shown.
- `ui/charts.spec.js`: for each `post_query` example, the right element renders (canvas / KPI tile / table); empty example shows "No data for … " text, not an empty chart; truncated example shows the "showing first N rows" note; warnings render as badges.

**Build:** `lib/chart_config.js`, `lib/format.js`, `lib/kpi.js`, `views/chart_card.js` (chart + title + warnings + ⋯ menu), `views/table.js`, `views/kpi_tile.js`.

**Accepted when**
- [ ] Every `post_query` contract example renders correctly in a UI test.
- [ ] Empty, NULL and truncated cases look different from real zeros.

---

## F3 — Report view

**Goal:** open a report and show all its charts with full transparency (FR-2.5).

**Tests first**
- `ui/report_view.spec.js`:
  - Opening a report calls `GET /api/reports/{id}` then `/data`; charts render in document order.
  - One chart failing (example `ok_one_chart_failing`) → error card for that chart only.
  - "Details" drawer per chart shows interpretation, SQL (monospace, copyable), metrics used, filters, as-of, row count.
  - Model-changed note shows when the version has `model_changed: true`.
  - Loading state while waiting; refresh button re-runs `/data`.

**Build:** `views/report_view.js`, `views/details_drawer.js`.

**Accepted when**
- [ ] All scenarios above pass; one failing chart never blanks the report.

---

## F4 — Report editing via UI (no chat)

**Goal:** full CRUD with buttons (FR-1.7), saving versions.

**Tests first**
- `unit/report_edit.test.js`: pure functions on a report doc — rename, add chart, remove chart, move up/down, change viz type, change title; each returns a new doc (no mutation) that validates against `contract/schemas/report_doc.json` (validated in the test with a tiny schema check or by comparing to examples).
- `ui/report_edit.spec.js`:
  - New report → `POST /api/reports`; appears in list.
  - Rename / reorder / remove chart / change chart type → `PUT` with the correct `base_version` and doc.
  - 409 conflict example → message "This report changed elsewhere" and the latest version reloads.
  - Delete → confirm dialog → `DELETE`; cancel does nothing.
  - Trash view lists deleted reports; Restore → `POST …/undelete`.

**Build:** `lib/report_edit.js`, `views/report_toolbar.js`, `views/confirm_dialog.js`, `views/trash.js`.

**Accepted when**
- [ ] Every edit sends the right request with `base_version`; conflict handled; delete always confirmed.

---

## F5 — Version history

**Goal:** see, compare and restore versions (FR-1.9).

**Tests first**
- `unit/diff_text.test.js`: each diff kind in `contract/schemas/diff.json` → readable line ("Chart 'Revenue by region': line → bar").
- `ui/history.spec.js`: history panel lists versions (number, source icon ui/nl/restore/upgrade, summary, time, prompt if NL); select two → diff shown; "View" shows a read-only render of that version; "Restore" → `POST …/restore` → report reloads at the new version; model-changed versions are marked.

**Build:** `lib/diff_text.js`, `views/history_panel.js`.

**Accepted when**
- [ ] All diff kinds render as text; restore flow works against mock examples.

---

## F6 — Chat panel

**Goal:** natural-language CRUD with preview before save (FR-1, FR-1.8, tech design §5).

**Tests first**
- `unit/chat.test.js`: `chatReducer(state, response)` for each `contract/examples/post_chat/*` case → next UI state (preview / clarify / suggestions / confirm-delete / error / opened report); context sent with each message (current report and chart ids).
- `ui/chat.spec.js`:
  - Send a message → `POST /api/chat` with text + context; input disabled while waiting.
  - `create_chart_preview` → preview card with chart + interpretation + SQL + **Save** / **Discard**; Save → `PUT` new report version (or `POST` new report); Discard → nothing saved.
  - `update` preview shows what changed before saving.
  - `clarify` → question with clickable options; clicking sends the option as the next message.
  - `unsupported` → message + suggested metrics as clickable chips.
  - `delete_needs_confirm` → confirm dialog (reuse F4).
  - Error / LLM unavailable → message in chat; rest of the app still usable.
  - "No, I meant…" follow-up keeps context.

**Build:** `lib/chat.js`, `views/chat_panel.js`, `views/preview_card.js`.

**Accepted when**
- [ ] Every chat contract example has a UI test; nothing is saved without the user clicking Save or confirming.

---

## F7 — Metric catalog, CSV, polish (can start after F1)

**Goal:** remaining MVP UI (FR-2.2, FR-2.6) and usability.

**Tests first**
- `ui/catalog.spec.js`: catalog lists metrics and dimensions with description and SQL; search filters the list; unavailable items greyed out with the reason; clicking a metric pre-fills the chat ("Show me revenue …").
- `ui/csv.spec.js`: CSV button requests `…/charts/{chart_id}/csv` and triggers a download.
- `ui/a11y.spec.js`: keyboard can reach chat input, Save/Discard, dialogs; dialogs trap focus and close on Esc; buttons have accessible names.
- `ui/no_console_errors.spec.js`: every page/flow above produces no console errors.

**Build:** `views/catalog.js`, CSV button in chart menu, keyboard/focus handling, empty states, CSS polish.

**Accepted when**
- [ ] All tests pass; a user can find any metric and its definition in ≤ 2 clicks.
- [ ] Ready for I1: all frontend suites green against mocks, plus a smoke run of `tests/frontend/ui` against the real backend once B6 is done.
