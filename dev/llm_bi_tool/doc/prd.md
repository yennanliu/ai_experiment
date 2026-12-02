# LLM BI Tool — Product Requirements Document (PRD)

> Status: Draft · Scope: MVP · Last updated: 2026-12-02
>
> **What** the product must do and how we know it works. Terms are defined in the [general spec](spec.md) §2; **how** it is built is in the [tech design](tech_design.md).

## 1. Problem

People who run the business (sales, ops, product) need numbers every day — revenue by region, orders this week, how a cohort is doing — but the data sits in a database they can't query. Today they either wait for an analyst, or copy numbers between spreadsheets and get different answers for the same question.

LLM chat tools can write SQL, but they guess at business logic (which orders count as revenue? are refunds subtracted?). A plausible but wrong number is worse than no number.

**We want:** a tool where a user describes the report or chart they want in plain English, gets it in seconds, and can trust the numbers — because the business logic is defined once, reviewed, and shown with every answer.

## 2. Users

| Persona | Who | Needs |
|---|---|---|
| **Business user** (primary) | Knows the business, not SQL. Sales lead, ops manager, PM. | Ask questions and build/edit reports by typing; trust the numbers; see what a number means. |
| **Data owner** | Analyst or developer who knows the data. | Define metrics once (semantic model); see what users ask for that isn't defined yet; check the SQL behind any number. |
| **Operator** | Developer running the app. | Simple local setup (`uv`), logs, tests. |

MVP is single-user, run locally; no login.

## 3. Goals and Non-Goals

### Goals (MVP)
1. Create, read, update and delete **reports** and **charts** through natural language (and through basic UI buttons).
2. Answer ad-hoc metric questions ("how many active users last week?") with a number plus the SQL behind it.
3. Connect to and query a SQLite database.
4. Make generated numbers trustworthy: correct metric logic, valid SQL, reproducible results.
5. Keep a version history of every report, with undo and restore.

### Non-Goals (MVP)
- Multiple databases / warehouses (Postgres, BigQuery…) — the design leaves a seam for them.
- Multi-user auth, roles, sharing, permissions.
- Scheduled reports, alerts, email delivery.
- Dashboards with cross-filtering, drill-down.
- Writing to the analytics database (the app is **read-only** on business data).
- Free-form, LLM-written SQL (a possible later "raw SQL" mode, see [spec](spec.md) §7).

---

## 4. User Stories

| ID | As a… | I want to… | So that… | Requirements |
|---|---|---|---|---|
| US-1 | business user | type "monthly revenue by region for the last 6 months as a bar chart" | I get a chart without writing SQL | FR-1.1, FR-2.3 |
| US-2 | business user | ask "how many orders last week?" | I get one number quickly | FR-2.1 |
| US-3 | business user | create a report and add charts to it by chat or buttons | I have one page for my weekly review | FR-1.2, FR-1.7 |
| US-4 | business user | say "make it a line chart and only show North" | I can refine without starting over | FR-1.4 |
| US-5 | business user | see a preview before anything is saved | a misread request doesn't change my report | FR-1.8 |
| US-6 | business user | read, in plain English, how my question was understood, and the SQL | I can tell if the number answers my question | FR-2.5, FR-4.5 |
| US-7 | business user | be asked a clarifying question when I'm vague | I don't get a confident answer to the wrong question | FR-1.6 |
| US-8 | business user | be told clearly when something can't be answered, with the closest alternatives | I don't get a made-up number | FR-1.6, FR-4.3 |
| US-9 | business user | see the history of a report, compare versions, and undo | mistakes are cheap to fix | FR-1.9 |
| US-10 | business user | delete a report and get it back if I was wrong | deletes are safe | FR-1.5 |
| US-11 | business user | browse every metric with its definition | I know what "revenue" means here | FR-2.2 |
| US-12 | business user | download a chart's data as CSV | I can use it elsewhere | FR-2.6 |
| US-13 | business user | see KPI tiles with change vs. the previous period | I see trends at a glance | FR-2.4, FR-2.7 |
| US-14 | data owner | define each metric once in a reviewed file | every report uses the same logic | FR-4.1, FR-4.7 |
| US-15 | data owner | be warned when a number looks wrong (empty, NULLs, totals that don't add up) | bugs are caught before users rely on them | FR-4.8 |
| US-16 | data owner | see which questions users asked that the model couldn't answer | I know which metrics to add next | FR-1.6 (logged) |
| US-17 | operator | point the app at a SQLite file and run it with `uv` | setup takes minutes | FR-3.1, FR-3.4 |

## 5. Functional Requirements

### FR-1 Natural-language CRUD of reports and charts
| ID | Requirement |
|---|---|
| FR-1.1 | User can **create** a chart by describing it ("line chart of daily signups in November"). |
| FR-1.2 | User can **create** a report and add charts to it ("make a 'Sales Overview' report with revenue by month and top 10 products"). |
| FR-1.3 | User can **read/list** reports and charts ("show me my reports", "open Sales Overview"). |
| FR-1.4 | User can **update** a chart or report ("make it a bar chart", "filter to Taiwan only", "rename it to Q4 Sales", "move the revenue chart to the top"). Updates refer to the currently open chart/report unless another is named. |
| FR-1.5 | User can **delete** a chart or report. Deletes require an explicit confirm step and are **soft deletes** (restorable). |
| FR-1.6 | Every NL action is classified into an **intent** (`create_chart`, `update_chart`, `delete_chart`, `create_report`, `update_report`, `delete_report`, `list`, `open`, `ask_metric`, `clarify`, `unsupported`). If the request is ambiguous, the app asks a clarifying question instead of guessing. |
| FR-1.7 | The same CRUD operations are available via plain UI controls (buttons / menus) so NL is never the only path. |
| FR-1.8 | NL-created or NL-edited charts are shown as a **preview** first; the change is saved only when the user accepts it. |
| FR-1.9 | Every saved change creates a new **report version**. User can view history, see what changed between two versions, undo, and restore any earlier version (tech design §7). |

### FR-2 Metrics and numbers
| ID | Requirement |
|---|---|
| FR-2.1 | User can ask a one-off question and get a number or small table ("total revenue last month"). |
| FR-2.2 | A **metric catalog** page lists every metric and dimension with its description and exact SQL definition. |
| FR-2.3 | Supported query shapes: metric(s) × up to 2 dimensions, time grain (day/week/month/quarter/year), time range (absolute or relative: "last 7 days", "this quarter"), filters (`=, !=, in, not in, >, >=, <, <=, between, is null`), sort, top-N limit. |
| FR-2.4 | Reports can include **KPI tiles** (single number with optional period-over-period change). |
| FR-2.5 | Every result shows: the number(s), the metric definitions used, the filters/time range applied, the generated SQL, row count and "as of" timestamp. |
| FR-2.6 | Results can be downloaded as CSV. |
| FR-2.7 | Supported post-aggregation **transforms**: period-over-period change and percent of total (MVP); cumulative, rank, moving average (later). See tech design §3.5. |

### FR-3 Data source connection
| ID | Requirement |
|---|---|
| FR-3.1 | App connects to one SQLite file configured via env/config (`DATA_DB_PATH`). |
| FR-3.2 | App introspects the schema (tables, columns, types) on startup and whenever the DB file changes, and checks it against the semantic layer. Metrics/dimensions whose tables or columns are missing are marked **unavailable** with the exact reason; the rest keep working (tech design §8). `STRICT_SCHEMA=true` makes any mismatch a startup error instead. |
| FR-3.3 | Data DB is opened **read-only** (`file:...?mode=ro` URI). |
| FR-3.4 | A sample dataset (e.g. an e-commerce schema: `customers`, `orders`, `order_items`, `products`) plus a seed script ship with the repo for demos and tests. |

### FR-4 Correctness of generated numbers
| ID | Requirement |
|---|---|
| FR-4.1 | Metric logic comes **only** from the semantic layer. The LLM selects metrics by name; it never writes the aggregation formula. |
| FR-4.2 | SQL is produced by a deterministic **compiler** from the query spec, not written free-form by the LLM (tech design §4). |
| FR-4.3 | The query spec is validated against the semantic layer before compiling: unknown metric/dimension/filter field → rejected with a helpful message; invalid metric × dimension combinations (no safe join path) → rejected. Full rule list, examples and tests in tech design §3.6. |
| FR-4.4 | Compiled SQL is checked before running: single `SELECT` (optionally with `WITH`) only, parsed successfully, `EXPLAIN` succeeds, row limit applied, timeout applied. |
| FR-4.5 | The app **echoes back its interpretation** in plain English ("Revenue (paid orders only), grouped by month, 2026-09-01 → 2026-11-30") so the user can catch a misread request. |
| FR-4.6 | A **golden test set** of (question → expected query spec → expected result) pairs runs in CI; metric definitions have unit tests against fixture data with hand-computed answers. |
| FR-4.7 | Saved charts store the query spec (not the SQL text), so a fix to a metric definition flows to every chart that uses it. Each report version records the semantic-layer version it was saved under. |
| FR-4.8 | Result checks flag suspicious output: empty result, NULLs in a metric, a share > 100%, duplicate group keys, and a **reconciliation check** — for additive metrics, the sum across groups must equal the ungrouped total (catches dropped or double-counted rows). |

## 6. Non-Functional Requirements

| Area | Requirement (MVP target) |
|---|---|
| **Correctness** | 100% of golden-set metric results match expected values. ≥ 90% of golden-set NL questions map to the expected query spec. A wrong number is a P0 bug. |
| **Transparency** | SQL, metric definitions and interpretation are visible for every result. Nothing is hidden behind the LLM. |
| **Fail loud** | When the app is not sure a number is right, it shows an error or warning, never a silent best guess. |
| **Security** | Data DB is read-only. Only compiled `SELECT`s run. No user-supplied raw SQL in MVP. LLM API key comes from env, never committed. Only schema + semantic layer (not row data) is sent to the LLM, except for small distinct-value samples of dimension columns flagged `sample_values: true`. |
| **Performance** | NL → result p50 < 5 s, p95 < 10 s (LLM-dominated). SQL timeout 10 s. Result row cap 10,000 (charts show ≤ 1,000 points). |
| **Reliability** | LLM failures/timeouts return a clear error; the user can retry. Saved reports still render and UI CRUD still works without the LLM. One broken chart never breaks the rest of a report. |
| **Reproducibility** | Same saved spec + same semantic layer + same data → same numbers. LLM calls use temperature 0 and structured (tool/JSON-schema) output. |
| **Auditability** | Report history is append-only; nothing is overwritten. Every request is logged (tech design §6). |
| **Simplicity / maintainability** | One Python process, no build step for the frontend, a handful of dependencies, no ORM or migration framework. Managed with `uv`; `uv.lock` committed. |
| **Portability** | Runs locally on macOS/Linux with `uv run`. DB layer isolated so Postgres etc. can be added later. |
| **Usability** | Works in a current desktop browser. A user who knows the business but not SQL can build a report in < 2 minutes. |

## 7. Success Metrics (MVP)

| Metric | Target | How measured |
|---|---|---|
| Metric correctness | 100% of test metrics match hand-computed values | Integration tests on the fixture DB |
| NL understanding | ≥ 90% of golden questions → expected query spec | Golden set run with the real LLM |
| Wrong-number incidents | 0 known wrong numbers shown without a warning | Bug tracker; every case gets a regression test |
| Time to first report | A new user builds a 3-chart report in < 2 minutes | Timed walkthrough with 3 users |
| Latency | `/api/chat` p50 < 5 s, p95 < 10 s | Measured on the golden set |
| Unsupported questions | Tracked weekly; trend down as metrics are added | `query_log` status `unsupported` |

## 8. Release Scope

| In MVP | Later (see [spec](spec.md) §7) |
|---|---|
| One SQLite source, read-only | More data sources |
| NL + UI CRUD of reports and charts, preview before save | Raw-SQL mode |
| Metric catalog, interpretation echo, SQL shown | Metric editor UI |
| Version history, diff, undo, soft delete | Auth, sharing, multi-user |
| KPI tiles, period-over-period, % of total, CSV | Scheduled reports, alerts, drill-down, more transforms |
