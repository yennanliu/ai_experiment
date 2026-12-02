# LLM BI Tool — General Spec (v0.4)

> Status: Draft · Scope: MVP · Last updated: 2026-12-02

## 0. Documents

| Doc | Answers | Audience |
|---|---|---|
| **`spec.md`** (this file) | What is this, the key ideas, terms, risks, what comes later | Everyone — start here |
| [`prd.md`](prd.md) | **What** it must do: problem, users, user stories, functional & non-functional requirements, success metrics | Product, reviewers, both engineers |
| [`tech_design.md`](tech_design.md) | **How** it is built: architecture, semantic layer, validation, compiler, flows, storage, versioning, errors, API, testing | Engineers |
| [`plan.md`](plan.md) → [`plan_backend.md`](plan_backend.md), [`plan_frontend.md`](plan_frontend.md) | **In what order**: stages, TDD rules, API contract, acceptance criteria | Engineers / agents |

Changelog: v0.1 first draft · v0.2 flows, storage, versioning, edge cases, semantic layer, validation · v0.3 model versions, build vs. reuse, testing · v0.4 split into general spec, PRD and tech design.

## 1. Summary

A small analytics app where a user types requests in plain English — *"create a report of weekly revenue by region for the last 3 months"*, *"change that chart to a bar chart"*, *"delete the churn report"* — and the app turns them into SQL against a SQLite database, runs it, and shows the numbers and charts.

The guiding rule is **numbers must be right**. The LLM is used to *understand intent*; it is not trusted to invent business logic. Metric definitions live in a reviewed, version-controlled **semantic layer**, and every generated query is validated before it runs and shown to the user afterwards.

**Stack:** Python (managed with `uv`), SQLite, plain HTML + JavaScript frontend (no build step).

**Principle:** keep it simple first; every "later" item in this doc is deliberately out of the MVP.

## 2. Key Concepts

| Term | Meaning |
|---|---|
| **Data source** | A SQLite file the app reads from (read-only). |
| **Semantic layer** | A YAML file that maps business words ("revenue", "region") to exact SQL: tables and joins, **dimensions** (fields to group or filter by), **metrics** (aggregations with fixed formulas) and **derived tables** (reviewed SQL for multi-step logic). The single source of truth for business logic. See [tech design](tech_design.md) §3. |
| **Metric** | A named, defined measure, e.g. `revenue = SUM(orders.amount) WHERE orders.status = 'paid'`. |
| **Dimension** | A named attribute to group or filter by, e.g. `region = customers.region`. |
| **Query spec** | A structured JSON object the LLM produces: which metrics, dimensions, filters, time range, grain, sort, limit. Compiled to SQL by deterministic code. |
| **Chart** | A query spec + visualization settings (type, axes, title). Lives inside a report. |
| **Report** | A named, ordered collection of charts and KPI tiles, stored as one JSON document. |
| **Report version** | An immutable snapshot of a report's JSON document. Every change creates a new version. |

## 3. Design Principles

1. **Numbers must be right.** A wrong-but-plausible number is the worst failure. When unsure, show an error or a warning, never a silent guess.
2. **The LLM picks from a menu; it doesn't write the math.** It turns English into a structured query spec using names from the semantic layer. Deterministic code turns that into SQL ([tech design](tech_design.md) §3–4).
3. **Business logic is written once.** Metrics live in a reviewed, tested YAML file in git; every report uses it.
4. **Show your work.** Every number comes with its interpretation in plain English, the metric definitions and the SQL.
5. **Read-only on business data.** The app never writes to the data source.
6. **Nothing is lost.** Report changes are append-only versions; deletes are soft.
7. **Keep it simple first.** One Python process, SQLite, plain HTML + JS, no build step, few dependencies. Iterate later.

## 4. System at a Glance

```
Browser (HTML + JS)  ──JSON──►  Python backend (FastAPI)
                                  │
   user text ─► LLM ─► query spec ─► validate ─► compile to SQL ─► guard ─► run (read-only) ─► check ─► preview
                                  │                                                          │
                          semantic/model.yaml                                         data.db (SQLite)
                                  │
                         app.db: reports, versions, query log
```

Details: [tech design](tech_design.md) §1 (architecture) and §5 (end-to-end flow chart).

## 5. Scope

MVP goals and non-goals are in [PRD](prd.md) §3. In short: one SQLite source, natural-language and button-driven CRUD of reports and charts, trustworthy metrics with full transparency, and version history — single-user, run locally.

## 6. Risks & Open Questions

| Risk / question | Mitigation / decision needed |
|---|---|
| Semantic layer can't express a question users ask. | Return `unsupported` + suggest closest metrics; log it; add metrics/derived tables based on the log. Raw-SQL mode is a later option. |
| LLM picks a plausible but wrong metric (e.g. `order_count` vs `customer_count`). | Interpretation echo, clear metric descriptions, golden tests, clarify when unsure. |
| Relative dates / timezone ambiguity ("last week" = Mon–Sun?). | Fixed, documented conventions (ISO weeks, configured TZ); resolved range always shown. |
| Semantic layer grows hard to maintain. | Keep it in git with tests; consider adopting dbt MetricFlow / Cube if it outgrows a single YAML file. |
| Who maintains `model.yaml`? | Open: developer-edited for MVP; a metric editor UI later. |
| Which LLM model / budget? | Default to a Claude model via config; measure golden-set accuracy and latency before choosing. |
| Single-user assumption. | Acceptable for MVP; add auth + `owner` columns later. |

## 7. Later (post-MVP backlog)

- Additional data sources (Postgres, DuckDB, BigQuery) via a `DataSource` interface.
- Raw-SQL mode for questions the semantic layer can't express: LLM-written SQL, clearly labelled *unverified*, still passes the SQL Guard, and needs user review before saving.
- More transforms: cumulative, rank, moving average.
- Result cache and pre-aggregated tables.
- Metric editor UI.
- Auth, multi-user, sharing.
- Scheduled reports & alerts.
- Dashboard filters, drill-down.
- LLM-written summaries of results ("revenue grew 12% MoM, driven by North").
