# LLM BI Tool — Product & Technical Spec (v0.2)

> Status: Draft · Scope: MVP · Last updated: 2026-12-02
>
> v0.2: added the end-to-end flow chart (§6.5), storage and migrations (§6.6), report versioning (§6.7), edge-case handling (§6.8), a fuller semantic-layer section with complex-query support (§6.3), and query-spec validation rules, examples and unit tests (§6.3.6).

## 1. Summary

A small analytics app where a user types requests in plain English — *"create a report of weekly revenue by region for the last 3 months"*, *"change that chart to a bar chart"*, *"delete the churn report"* — and the app turns them into SQL against a SQLite database, runs it, and shows the numbers and charts.

The guiding rule is **numbers must be right**. The LLM is used to *understand intent*; it is not trusted to invent business logic. Metric definitions live in a reviewed, version-controlled **semantic layer**, and every generated query is validated before it runs and shown to the user afterwards.

**Stack:** Python (managed with `uv`), SQLite, plain HTML + JavaScript frontend (no build step).

**Principle:** keep it simple first; every "later" item in this doc is deliberately out of the MVP.

---

## 2. Goals and Non-Goals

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
- Free-form, LLM-written SQL (a possible later "raw SQL" mode, see §9).

---

## 3. Key Concepts

| Term | Meaning |
|---|---|
| **Data source** | A SQLite file the app reads from (read-only). |
| **Semantic layer** | A YAML file that maps business words ("revenue", "region") to exact SQL: tables and joins, **dimensions** (fields to group or filter by), **metrics** (aggregations with fixed formulas) and **derived tables** (reviewed SQL for multi-step logic). The single source of truth for business logic. See §6.3. |
| **Metric** | A named, defined measure, e.g. `revenue = SUM(orders.amount) WHERE orders.status = 'paid'`. |
| **Dimension** | A named attribute to group or filter by, e.g. `region = customers.region`. |
| **Query spec** | A structured JSON object the LLM produces: which metrics, dimensions, filters, time range, grain, sort, limit. Compiled to SQL by deterministic code. |
| **Chart** | A query spec + visualization settings (type, axes, title). Lives inside a report. |
| **Report** | A named, ordered collection of charts and KPI tiles, stored as one JSON document. |
| **Report version** | An immutable snapshot of a report's JSON document. Every change creates a new version. |

---

## 4. Functional Requirements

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
| FR-1.9 | Every saved change creates a new **report version**. User can view history, see what changed between two versions, undo, and restore any earlier version (§6.7). |

### FR-2 Metrics and numbers
| ID | Requirement |
|---|---|
| FR-2.1 | User can ask a one-off question and get a number or small table ("total revenue last month"). |
| FR-2.2 | A **metric catalog** page lists every metric and dimension with its description and exact SQL definition. |
| FR-2.3 | Supported query shapes: metric(s) × up to 2 dimensions, time grain (day/week/month/quarter/year), time range (absolute or relative: "last 7 days", "this quarter"), filters (`=, !=, in, not in, >, >=, <, <=, between, is null`), sort, top-N limit. |
| FR-2.4 | Reports can include **KPI tiles** (single number with optional period-over-period change). |
| FR-2.5 | Every result shows: the number(s), the metric definitions used, the filters/time range applied, the generated SQL, row count and "as of" timestamp. |
| FR-2.6 | Results can be downloaded as CSV. |
| FR-2.7 | Supported post-aggregation **transforms**: period-over-period change and percent of total (MVP); cumulative, rank, moving average (later). See §6.3.5. |

### FR-3 Data source connection
| ID | Requirement |
|---|---|
| FR-3.1 | App connects to one SQLite file configured via env/config (`DATA_DB_PATH`). |
| FR-3.2 | App introspects the schema (tables, columns, types) on startup and whenever the DB file changes, and checks it against the semantic layer. Metrics/dimensions whose tables or columns are missing are marked **unavailable** with the exact reason; the rest keep working (§6.8). `STRICT_SCHEMA=true` makes any mismatch a startup error instead. |
| FR-3.3 | Data DB is opened **read-only** (`file:...?mode=ro` URI). |
| FR-3.4 | A sample dataset (e.g. an e-commerce schema: `customers`, `orders`, `order_items`, `products`) plus a seed script ship with the repo for demos and tests. |

### FR-4 Correctness of generated numbers
| ID | Requirement |
|---|---|
| FR-4.1 | Metric logic comes **only** from the semantic layer. The LLM selects metrics by name; it never writes the aggregation formula. |
| FR-4.2 | SQL is produced by a deterministic **compiler** from the query spec, not written free-form by the LLM (§6.4). |
| FR-4.3 | The query spec is validated against the semantic layer before compiling: unknown metric/dimension/filter field → rejected with a helpful message; invalid metric × dimension combinations (no safe join path) → rejected. Full rule list, examples and tests in §6.3.6. |
| FR-4.4 | Compiled SQL is checked before running: single `SELECT` (optionally with `WITH`) only, parsed successfully, `EXPLAIN` succeeds, row limit applied, timeout applied. |
| FR-4.5 | The app **echoes back its interpretation** in plain English ("Revenue (paid orders only), grouped by month, 2026-09-01 → 2026-11-30") so the user can catch a misread request. |
| FR-4.6 | A **golden test set** of (question → expected query spec → expected result) pairs runs in CI; metric definitions have unit tests against fixture data with hand-computed answers. |
| FR-4.7 | Saved charts store the query spec (not the SQL text), so a fix to a metric definition flows to every chart that uses it. Each report version records the semantic-layer version it was saved under. |
| FR-4.8 | Result checks flag suspicious output: empty result, NULLs in a metric, a share > 100%, duplicate group keys, and a **reconciliation check** — for additive metrics, the sum across groups must equal the ungrouped total (catches dropped or double-counted rows). |

---

## 5. Non-Functional Requirements

| Area | Requirement (MVP target) |
|---|---|
| **Correctness** | 100% of golden-set metric results match expected values. ≥ 90% of golden-set NL questions map to the expected query spec. A wrong number is a P0 bug. |
| **Transparency** | SQL, metric definitions and interpretation are visible for every result. Nothing is hidden behind the LLM. |
| **Fail loud** | When the app is not sure a number is right, it shows an error or warning, never a silent best guess. |
| **Security** | Data DB is read-only. Only compiled `SELECT`s run. No user-supplied raw SQL in MVP. LLM API key comes from env, never committed. Only schema + semantic layer (not row data) is sent to the LLM, except for small distinct-value samples of dimension columns flagged `sample_values: true`. |
| **Performance** | NL → result p50 < 5 s, p95 < 10 s (LLM-dominated). SQL timeout 10 s. Result row cap 10,000 (charts show ≤ 1,000 points). |
| **Reliability** | LLM failures/timeouts return a clear error; the user can retry. Saved reports still render and UI CRUD still works without the LLM. One broken chart never breaks the rest of a report. |
| **Reproducibility** | Same saved spec + same semantic layer + same data → same numbers. LLM calls use temperature 0 and structured (tool/JSON-schema) output. |
| **Auditability** | Report history is append-only; nothing is overwritten. Every request is logged (§6.6). |
| **Simplicity / maintainability** | One Python process, no build step for the frontend, a handful of dependencies, no ORM or migration framework. Managed with `uv`; `uv.lock` committed. |
| **Portability** | Runs locally on macOS/Linux with `uv run`. DB layer isolated so Postgres etc. can be added later. |
| **Usability** | Works in a current desktop browser. A user who knows the business but not SQL can build a report in < 2 minutes. |

---

## 6. High-Level Design

### 6.1 Architecture

```
┌──────────────────────────── Browser (HTML + JS) ────────────────────────────┐
│  Chat box  │  Report view (KPI tiles + charts via Chart.js)  │  Metric catalog │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ JSON over HTTP
┌───────────────────────────────▼─────────────────────────────────────────────┐
│                         Python backend (FastAPI)                            │
│                                                                             │
│  /api/chat ──► NL Orchestrator ──► LLM client (structured output)           │
│                     │                                                       │
│                     ├─► Intent: CRUD ───────────► Report service ────────┐  │
│                     │                             (versions)             │  │
│                     └─► Query spec ─► Validator ─► SQL Compiler          │  │
│                                          ▲              │                │  │
│                                   Semantic layer        ▼                │  │
│                                    (YAML)         SQL Guard              │  │
│                                                         │                │  │
│                                                   Query Executor         │  │
│                                                         │                │  │
│                                                  Result checks           │  │
└─────────────────────────────────────────────────────────┼────────────────┼──┘
                                                          ▼                ▼
                                              data.db (SQLite, RO)   app.db (SQLite)
                                              business data          reports, versions,
                                                                     query_log
```

Two SQLite files keep business data and app state separate: the app never writes to `data.db`.

### 6.2 Components

| Component | Responsibility |
|---|---|
| **Frontend** (`static/`) | `index.html`, `app.js`, `style.css`. Chat panel, report canvas, metric catalog, SQL/interpretation drawer, version history panel. Chart.js vendored as a static file (no CDN, no bundler). Talks to backend with `fetch`. |
| **API layer** | FastAPI routes; serves static files and JSON endpoints. |
| **NL Orchestrator** | Builds the LLM prompt (metric catalog, current context: open report/chart spec, recent turns), calls the LLM with a JSON schema / tool definition, returns an `Action` (intent + payload). Handles `clarify`/`unsupported` and one repair retry. |
| **LLM client** | Thin wrapper over the provider SDK (default: Anthropic Claude API, e.g. `claude-sonnet-5-5`; model configurable). Temperature 0, structured output, timeout + 1 retry. Swappable. |
| **Semantic layer** | Loads `semantic/model.yaml`; exposes metrics, dimensions, derived tables, join graph; checks it against the introspected schema. |
| **Validator** | Checks a query spec against the semantic layer and supported operators; resolves relative dates to absolute ones (server clock, configurable timezone). |
| **SQL Compiler** | Pure function `spec → (sql, params)`. Picks the base table, adds derived tables as CTEs, joins along the declared join graph, applies filters as bound parameters, groups by dimensions + time grain, applies transforms, orders, limits. |
| **SQL Guard** | Parses SQL (`sqlglot`), asserts a single `SELECT`/`WITH … SELECT`, no PRAGMA/ATTACH/DDL/DML, runs `EXPLAIN`, enforces limit. Defense in depth even though SQL is compiled. |
| **Query Executor** | Runs on a read-only connection with a timeout (`sqlite3` progress handler), returns columns + rows + timing. |
| **Result checks** | Heuristics and the reconciliation check from FR-4.8; attach warnings to the response. |
| **Report service** | Reports and their versions in `app.db`: create, edit (new version), soft delete, restore, history, diff. |

### 6.3 Semantic layer in detail

#### 6.3.1 What it is

The semantic layer is a **dictionary between business language and the database**. A user says "revenue by region"; the database only knows `orders.amount`, `orders.status`, `customers.region` and how those tables join. The semantic layer writes that translation down **once**, in a reviewed file:

- *"revenue" means `SUM(orders.amount)` for orders with `status = 'paid'`.*
- *"region" means `customers.region`, reached from `orders` through `orders.customer_id = customers.id`.*

Everything else in the system reads from this file:

| Who | Uses the semantic layer to… |
|---|---|
| **LLM** | Know what it can ask for. It sees a catalog of metric/dimension *names and descriptions* (not raw tables), and its output schema only allows those names. |
| **Validator** | Reject anything not defined, or any combination with no safe join path. |
| **Compiler** | Get the exact SQL expression, filters and joins for each name. |
| **Metric catalog page** | Show users what each number means. |
| **Tests** | Check each metric against hand-computed answers. |

The same idea exists in larger tools (dbt Semantic Layer / MetricFlow, LookML, Cube). This app uses a deliberately tiny version of it; adopting one of those later remains an option.

**Why not let the LLM read the raw schema and write SQL?** Because a raw schema doesn't say *which* orders count as revenue, whether refunds are subtracted, or which join double-counts. An LLM will guess plausibly and sometimes wrongly, and a wrong-but-plausible number is the worst failure for an analytics tool. With a semantic layer, business logic is decided by a person once, reviewed in a pull request, and tested; the LLM only picks from the menu.

**Who maintains it:** a developer/analyst edits `semantic/model.yaml` in git. Changes go through PR review and the metric tests. The file has a `version` field; its content hash is stored with every saved report version.

#### 6.3.2 Building blocks

| Block | Declares | Example |
|---|---|---|
| `tables` | Physical tables (or views): primary key, default time column, joins with **cardinality** | `orders`, joins `customers` many-to-one |
| `derived_tables` | A reviewed SQL `SELECT` used like a table (compiled as a CTE) — for multi-step logic | `customer_stats`: one row per customer with first order date and lifetime value |
| `dimensions` | Named SQL expressions to group/filter by; can transform columns | `region`, `order_month`, `price_band` (`CASE …`) |
| `metrics` | Aggregation + built-in filters + format; or a ratio of two metrics | `revenue`, `order_count`, `aov` |

#### 6.3.3 Example `model.yaml`

```yaml
version: 3

tables:
  orders:
    primary_key: id
    time_column: created_at
    joins:
      customers:      { on: "orders.customer_id = customers.id",               type: many_to_one }
      customer_stats: { on: "orders.customer_id = customer_stats.customer_id", type: many_to_one }
  customers:
    primary_key: id

derived_tables:
  customer_stats:
    description: "One row per customer: first paid order date, paid order count, lifetime value"
    primary_key: customer_id
    sql: |
      SELECT customer_id,
             MIN(created_at) AS first_order_at,
             COUNT(*)        AS paid_orders,
             SUM(amount)     AS lifetime_value
      FROM orders
      WHERE status = 'paid'
      GROUP BY customer_id

dimensions:
  region:       { sql: "customers.region", table: customers, sample_values: true }
  status:       { sql: "orders.status",    table: orders,    sample_values: true }
  price_band:
    table: orders
    sql: |
      CASE WHEN orders.amount < 500  THEN 'small'
           WHEN orders.amount < 2000 THEN 'medium'
           ELSE 'large' END
  cohort_month: { sql: "strftime('%Y-%m', customer_stats.first_order_at)", table: customer_stats }

metrics:
  revenue:
    description: "Sum of paid order amounts, in TWD"
    table: orders
    sql: "SUM(orders.amount)"
    filters: ["orders.status = 'paid'"]
    additive: true
    format: currency
  order_count:
    description: "Number of paid orders"
    table: orders
    sql: "COUNT(DISTINCT orders.id)"
    filters: ["orders.status = 'paid'"]
    additive: true
  aov:
    description: "Average order value = revenue / order_count"
    type: ratio
    numerator: revenue
    denominator: order_count
    format: currency
  avg_orders_per_customer:
    description: "Average number of paid orders per customer who has ordered"
    table: customer_stats
    sql: "AVG(customer_stats.paid_orders)"
```

#### 6.3.4 How a query spec becomes SQL (worked example)

User: *"monthly revenue and AOV by region for the last 3 months"*. The LLM returns:

```json
{
  "metrics": ["revenue", "aov"],
  "dimensions": ["region"],
  "time": { "grain": "month", "range": "last_3_months" },
  "filters": [],
  "sort": [{ "field": "month", "dir": "asc" }],
  "limit": 1000
}
```

The validator resolves `last_3_months` to `2026-09-01 … 2026-12-01` (exclusive). The compiler then:

1. Picks the base table from the metrics (`orders`).
2. Finds a join path to every dimension's table (`orders → customers`, many-to-one: safe). Uses `LEFT JOIN` so orders without a customer are kept and shown as `(unknown)` instead of silently dropped.
3. Puts each metric's own filters *inside* its aggregate (`CASE WHEN`), so metrics with different filters can share one query.
4. Builds ratios as `numerator / NULLIF(denominator, 0)` at the grouped level (never an average of per-row ratios).
5. Binds all user values as parameters.

```sql
SELECT
  strftime('%Y-%m-01', orders.created_at)                         AS month,
  COALESCE(customers.region, '(unknown)')                         AS region,
  SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END)    AS revenue,
  SUM(CASE WHEN orders.status = 'paid' THEN orders.amount END) * 1.0
    / NULLIF(COUNT(DISTINCT CASE WHEN orders.status = 'paid' THEN orders.id END), 0)
                                                                  AS aov
FROM orders
LEFT JOIN customers ON orders.customer_id = customers.id
WHERE orders.created_at >= :start AND orders.created_at < :end
GROUP BY 1, 2
ORDER BY 1
LIMIT 1000;
```

A dimension or metric that uses a derived table adds it as a CTE: *"revenue by cohort month"* compiles to `WITH customer_stats AS (…) SELECT strftime('%Y-%m', customer_stats.first_order_at) AS cohort_month, SUM(…) AS revenue FROM orders LEFT JOIN customer_stats ON … GROUP BY 1`.

#### 6.3.5 Can it handle complex queries?

Yes for most analytics questions, through three mechanisms that all keep SQL logic human-written and reviewed:

| Need | MVP? | How |
|---|---|---|
| Multi-table joins (incl. multi-hop, e.g. `order_items → orders → customers`) | ✅ | Declared joins; compiler walks the join graph |
| Column transformations (`CASE`, date parts, string ops, bucketing) | ✅ | Dimension `sql:` expressions |
| Metric-specific filters, `COUNT DISTINCT`, ratios | ✅ | Metric `filters:`, `sql:`, `type: ratio` |
| Multi-step logic: aggregate-of-aggregate, first purchase date, cohorts, lifetime value, dedup | ✅ | **Derived tables** → emitted as CTEs |
| Window functions inside a derived table (e.g. `ROW_NUMBER()` to pick each customer's latest order) | ✅ | Written in the derived table's SQL |
| Window logic on the result: period-over-period, % of total | ✅ | Built-in **transforms**: compiler wraps the aggregate in a CTE and applies `LAG()` / `SUM() OVER ()` |
| Cumulative, rank, moving average | Later | More built-in transforms, same mechanism |
| Many-to-many / fan-out joins (e.g. revenue by product *and* by tag) | ❌ rejected | Later: pre-aggregate in a derived table, or symmetric aggregates |
| One-off questions the model can't express | ❌ | Returns `unsupported` + closest metrics; later: labelled "raw SQL" mode (§9) |

Transform example (`"transforms": [{"type": "period_over_period", "metric": "revenue"}]`):

```sql
WITH base AS ( /* the grouped query from §6.3.4 */ )
SELECT *,
       revenue * 1.0 / NULLIF(LAG(revenue) OVER (PARTITION BY region ORDER BY month), 0) - 1
         AS revenue_pop_change
FROM base;
```

**Checks on the YAML itself (at startup):** every referenced table/column exists; each derived table's SQL parses, passes `EXPLAIN`, and returns the declared columns; join graph has no ambiguous paths; metric names are unique.

#### 6.3.6 Validating a query spec

The validator is a **pure function**: `validate(spec: dict, model: SemanticModel, now: datetime) -> ValidatedSpec`, raising `ValidationFailed(errors)` otherwise. It touches no database and no LLM, and `now` is passed in, so it is fast and fully unit-testable.

It runs in two stages and **collects all errors** (not just the first), each with a code, a user-readable message, and suggestions. The same errors are sent back to the LLM for its one repair attempt (§6.5).

**Stage 1 — shape (Pydantic model).** Types, required fields, no unknown keys, `op` ∈ supported operators, `grain` ∈ `day|week|month|quarter|year`, `1 ≤ limit ≤ 10000`, `dir` ∈ `asc|desc`. Error code: `invalid_shape` with the JSON path.

**Stage 2 — meaning (against the semantic layer).**

| Code | Rule |
|---|---|
| `unknown_metric` / `unknown_dimension` | Name must exist (after resolving `aliases`). Suggest closest names (edit distance). |
| `metric_unavailable` | Metric/dimension exists but was disabled by the schema check (§6.8); message gives the reason. |
| `too_many_dimensions` | At most 2 dimensions (plus time). |
| `incompatible_metrics` | All metrics in one spec must share a base table (MVP). |
| `no_join_path` | Every dimension's table must be reachable from the base table. |
| `fanout_join` | The path must be many-to-one / one-to-one only. |
| `unknown_filter_field` | Filters apply to dimensions only (metric thresholds are a later `having` feature). |
| `bad_filter_values` | Value count fits the op: `between` = 2, `in` ≥ 1, `is null` = 0, others = 1. |
| `op_not_allowed_for_type` | `>`, `<`, `between` only on number/date dimensions. Dimension type comes from the column type, or `type:` in YAML for expressions. |
| `bad_value_type` | Value parses as the dimension's type (e.g. a date filter gets a valid ISO date). |
| `unknown_value` | For dimensions with `sample_values: true` whose full set of distinct values is known (≤ 200), the value must be one of them. A case-only mismatch (`north` → `North`) is fixed automatically; otherwise suggest the closest values. Catches the LLM writing "Taiwan" when the data says "TW". |
| `no_time_column` | A time grain/range needs a base table with a `time_column`. |
| `unknown_time_range` / `invalid_time_range` | Relative range must be a known keyword; absolute `start < end`. |
| `too_many_points` | Estimated points (time buckets × dimension values) ≤ 1,000; suggest a coarser grain. |
| `sort_field_not_selected` | Sort fields must be a selected metric, dimension or the time bucket. |
| `transform_invalid` / `transform_needs_time` | Transform's metric must be selected; period-over-period needs a time grain. |

**Output (`ValidatedSpec`)** is the normalized spec the compiler uses: aliases resolved to canonical names, value casing fixed, relative ranges turned into absolute `[start, end)` dates, defaults filled in (`limit`, sort). The interpretation echo is generated from this normalized spec, so the user sees exactly what was run.

**Date conventions:** `last_N_days|weeks|months|quarters|years` = the N **complete** periods before the current one; `this_month` etc. = start of the current period to `now`; weeks are ISO (Mon–Sun); timezone from `TZ`.

**Examples** (with `now = 2026-12-02`):

```jsonc
// ✅ valid → normalized
{ "metrics": ["sales"], "dimensions": ["region"],
  "filters": [{ "field": "region", "op": "in", "values": ["north", "South"] }],
  "time": { "grain": "month", "range": "last_3_months" } }
// → metrics ["revenue"] (alias), values ["North", "South"],
//   time 2026-09-01 ≤ t < 2026-12-01, limit 1000, sort by month asc

// ❌ two errors, both reported
{ "metrics": ["revnue"], "dimensions": ["country"] }
// → unknown_metric "revnue" (did you mean "revenue"?)
//   unknown_dimension "country" (did you mean "region"?)

// ❌ unsafe join
{ "metrics": ["revenue"], "dimensions": ["product_tag"] }
// → fanout_join: an order can have many tags, so revenue would be counted more than once

// ❌ wrong operator for the type
{ "metrics": ["revenue"], "filters": [{ "field": "region", "op": ">", "values": ["North"] }] }
// → op_not_allowed_for_type: ">" needs a number or date; region is text

// ❌ too fine
{ "metrics": ["revenue"], "time": { "grain": "day", "range": "last_5_years" } }
// → too_many_points: ~1,826 points; try grain "week" or "month"

// ❌ transform without time
{ "metrics": ["revenue"], "transforms": [{ "type": "period_over_period", "metric": "revenue" }] }
// → transform_needs_time
```

**Unit tests.** Yes — the validator is the easiest part of the system to test, and it should have the most tests. They use a small fixture model (`tests/fixtures/model.yaml`, which also declares a many-to-many `product_tag` dimension on purpose) and a fixed `now`:

```python
# tests/test_validator.py
import datetime as dt
import pytest
from llm_bi.semantic import load_model
from llm_bi.semantic.validator import validate, ValidationFailed

MODEL = load_model("tests/fixtures/model.yaml")
NOW = dt.datetime(2026, 12, 2, 10, 0, tzinfo=dt.timezone(dt.timedelta(hours=8)))
BASE = {"metrics": ["revenue"]}

def error_codes(spec):
    with pytest.raises(ValidationFailed) as e:
        validate(spec, MODEL, now=NOW)
    return {err.code for err in e.value.errors}

@pytest.mark.parametrize("patch, code", [
    ({"metrics": ["revnue"]},                                              "unknown_metric"),
    ({"dimensions": ["country"]},                                          "unknown_dimension"),
    ({"dimensions": ["region", "status", "price_band"]},                   "too_many_dimensions"),
    ({"metrics": ["revenue", "avg_orders_per_customer"]},                  "incompatible_metrics"),
    ({"dimensions": ["product_tag"]},                                      "fanout_join"),
    ({"filters": [{"field": "region", "op": "between", "values": ["A"]}]}, "bad_filter_values"),
    ({"filters": [{"field": "region", "op": ">", "values": ["North"]}]},   "op_not_allowed_for_type"),
    ({"filters": [{"field": "region", "op": "=", "values": ["Mars"]}]},    "unknown_value"),
    ({"time": {"grain": "day", "range": {"start": "2026-12-01", "end": "2026-11-01"}}}, "invalid_time_range"),
    ({"time": {"grain": "day", "range": "last_5_years"}},                  "too_many_points"),
    ({"sort": [{"field": "status", "dir": "asc"}]},                        "sort_field_not_selected"),
    ({"transforms": [{"type": "period_over_period", "metric": "revenue"}]}, "transform_needs_time"),
    ({"metrics": "revenue"},                                               "invalid_shape"),
])
def test_rejects(patch, code):
    assert code in error_codes({**BASE, **patch})

def test_reports_all_errors_at_once():
    assert error_codes({"metrics": ["revnue"], "dimensions": ["country"]}) == {
        "unknown_metric", "unknown_dimension"}

def test_suggests_closest_name():
    with pytest.raises(ValidationFailed) as e:
        validate({"metrics": ["revnue"]}, MODEL, now=NOW)
    assert e.value.errors[0].suggestions == ["revenue"]

def test_resolves_last_3_months_to_complete_months():
    v = validate({**BASE, "time": {"grain": "month", "range": "last_3_months"}}, MODEL, now=NOW)
    assert (v.time.start, v.time.end) == (dt.date(2026, 9, 1), dt.date(2026, 12, 1))

def test_normalizes_alias_and_value_case():
    v = validate({"metrics": ["sales"],
                  "filters": [{"field": "region", "op": "=", "values": ["north"]}]},
                 MODEL, now=NOW)
    assert v.metrics == ["revenue"]
    assert v.filters[0].values == ["North"]
```

Further test groups:

| Test | Checks |
|---|---|
| Date resolution table | Every relative keyword × several `now` values (month end, year end, leap day, Monday vs. Sunday) → expected `[start, end)`. |
| Schema drift | Fixture model referencing a missing column → that metric gives `metric_unavailable`, others still validate. |
| Golden specs | Every expected spec in `tests/golden/nl_cases.yaml` passes `validate` (no LLM needed, runs in CI). |
| Validate → compile → run | Valid specs compile and run on the fixture DB and return the hand-computed numbers (overlaps with metric tests). |
| Property test (optional, `hypothesis`) | Randomly generated specs either validate or fail with a known code — never crash. |

### 6.4 Correctness strategy (summary)

The LLM is allowed to make only one kind of mistake: **picking the wrong items from a fixed menu**. That mistake is visible (interpretation echo) and testable (golden set). It cannot produce a wrong *formula*.

| Layer | Guards against | Mechanism |
|---|---|---|
| Semantic layer | Wrong business logic | Formulas written once, PR-reviewed, unit-tested on fixture data |
| LLM output schema | Made-up names | JSON schema with `enum`s of valid metric/dimension names |
| Validator | Impossible or unsafe requests | Name checks, join-path and cardinality checks, date resolution |
| Compiler | Hand-rolled SQL mistakes | Deterministic code with snapshot tests; fan-out joins refused; `LEFT JOIN` + `(unknown)` bucket |
| SQL Guard | Anything unexpected reaching the DB | Parse, single SELECT, `EXPLAIN`, limit, read-only connection |
| Result checks | Wrong-looking output | Empty/NULL/>100%/duplicate-key warnings; reconciliation of group sums vs. total |
| Interpretation echo | Misunderstood question | Plain-English restatement + SQL shown; user corrects in chat |
| Golden set | Regressions in NL mapping | CI suite of question → expected spec → expected numbers |

### 6.5 End-to-end flow

Note the LLM turns the request into a **query spec**, not SQL; the compiler produces the SQL. And nothing is saved until the user accepts the preview.

```mermaid
flowchart TD
    A["User types a request<br/>e.g. monthly revenue by region as a bar chart, add it to Sales Overview"] --> B["POST /api/chat<br/>text + context: open report, open chart"]
    B --> C["Orchestrator builds prompt<br/>metric catalog + current spec + recent turns"]
    C --> D["LLM returns Action JSON<br/>intent + query spec + viz spec"]
    D --> E{"Intent?"}

    E -->|"clarify / unsupported"| F["Ask a question or suggest<br/>the closest metrics"]
    F --> A
    E -->|"list / open"| G["Read report from app.db"]
    G --> Z["UI renders"]
    E -->|"delete"| H{"User confirms?"}
    H -->|"yes"| I["Soft delete report or<br/>new version without the chart"]
    I --> Z
    H -->|"no"| Z
    E -->|"create / update / ask"| J["Validator<br/>names exist, safe join path, resolve dates"]

    J -->|"invalid, first time"| K["Send error back to LLM once"]
    K --> D
    J -->|"invalid again"| F
    J -->|"valid"| M["Compiler: spec to SQL + params"]
    M --> N["SQL Guard<br/>single SELECT, EXPLAIN, LIMIT"]
    N -->|"fails"| X["Error card + logged as a bug"]
    N -->|"ok"| O["Executor<br/>read-only data.db, timeout"]
    O -->|"error / timeout"| X
    O --> P["Result checks<br/>empty, NULLs, reconciliation"]
    P --> Q["Preview: chart + numbers +<br/>interpretation + SQL + warnings"]
    Q --> S{"User accepts?"}
    S -->|"No, I meant..."| A
    S -->|"Discard"| Z
    S -->|"Save"| T["Insert new report version<br/>in app.db"]
    T --> Z
```

**Opening a saved report** needs no LLM: load the report's current version → for each chart, validate → compile → guard → execute → check → render. Charts run independently, so one failing chart shows an error card while the others render.

**Update** ("make it a line chart and only show North"): the LLM receives the current chart's spec as context and returns a *patched* spec; the flow continues at the validator, and the preview shows what changed.

### 6.6 Storage, tables and migrations

**No per-report tables, no materialized data.** A report is only a *definition* (a JSON document of specs). Numbers are computed when the report is viewed, by re-running compiled SQL against `data.db`. This means:

- No tables to create when a user creates a report or chart, and no copying of business data.
- Numbers are always current; there is no stale copy to keep in sync.
- The app never needs write access to `data.db`.
- Fixing a metric definition fixes every report at once.

**`app.db` has a fixed schema** of three tables (§6.7 has the full DDL): `reports`, `report_versions`, `query_log`. It is created on first start.

**Schema migrations for `app.db`:** plain numbered SQL files (`store/migrations/0001_init.sql`, `0002_….sql`). On startup a ~20-line runner reads `PRAGMA user_version`, applies any newer files in order inside a transaction, and bumps `user_version`. No ORM, no Alembic.

**Spec-format migrations:** each report document carries `spec_format` (integer). If the query-spec JSON shape changes (e.g. `filters` becomes nested), an `upgrade_N_to_N+1(doc)` function is added. Documents are upgraded on read; the upgraded form is stored the next time the report is saved (as a new version with `source = 'upgrade'`), so history is never rewritten.

**Where views fit:** not needed by the app. Two optional uses:
- If the data owner already maintains SQLite views in `data.db` (e.g. cleaned tables), the semantic layer can point at a view exactly like a table.
- For logic the app's team owns, prefer `derived_tables` in YAML over views: they live in git with the metrics, are reviewed and tested together, and need no write access to `data.db`.

**Later, if queries get slow on large data:** a result cache table in `app.db` keyed by `(sql hash, params, data.db mtime)`, and/or pre-aggregated tables built by a separate job and declared in the semantic layer.

**`query_log`** records every request: user text, intent, query spec, compiled SQL, duration, row count, status (`ok | rejected | error`), error stage/code. It feeds debugging, the golden set, and decisions about which metrics to add.

### 6.7 Report versioning

**Model: a report is one JSON document; every change appends an immutable version.** Charts live inside the report document (with stable ids), so one version captures the whole report exactly as it looked. Ad-hoc answers that the user saves without naming a report go into a default report called *My charts*.

```sql
CREATE TABLE reports (
  id              INTEGER PRIMARY KEY,
  name            TEXT NOT NULL,
  current_version INTEGER NOT NULL,
  deleted_at      TEXT,                 -- soft delete; NULL = active
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
CREATE UNIQUE INDEX reports_active_name ON reports(name) WHERE deleted_at IS NULL;

CREATE TABLE report_versions (
  report_id       INTEGER NOT NULL REFERENCES reports(id),
  version         INTEGER NOT NULL,     -- 1, 2, 3, … per report
  parent_version  INTEGER,              -- version this edit was based on
  doc             TEXT NOT NULL,        -- full report JSON (below)
  spec_format     INTEGER NOT NULL,     -- JSON shape version (§6.6)
  semantic_hash   TEXT NOT NULL,        -- hash of model.yaml at save time
  source          TEXT NOT NULL,        -- ui | nl | restore | upgrade
  prompt          TEXT,                 -- user's words, if NL
  change_summary  TEXT,                 -- e.g. "Revenue by region: line → bar"
  created_at      TEXT NOT NULL,
  PRIMARY KEY (report_id, version)
);

CREATE TABLE query_log (
  id INTEGER PRIMARY KEY, ts TEXT NOT NULL, user_text TEXT, intent TEXT,
  query_spec TEXT, sql_text TEXT, duration_ms INTEGER, row_count INTEGER,
  status TEXT, error_stage TEXT, error_code TEXT, error TEXT
);
```

Report document (`doc`):

```json
{
  "name": "Sales Overview",
  "description": "Monthly sales health",
  "charts": [
    {
      "id": "c_7f3a",
      "title": "Revenue by region",
      "query_spec": { "metrics": ["revenue"], "dimensions": ["region"],
                      "time": { "grain": "month", "range": "last_6_months" } },
      "viz_spec":   { "type": "bar", "x": "month", "y": ["revenue"], "series": "region" }
    },
    { "id": "c_91b0", "title": "AOV", "query_spec": { "metrics": ["aov"] },
      "viz_spec": { "type": "kpi", "compare": "period_over_period" } }
  ]
}
```

Chart order is the array order. Chart ids stay the same across versions so the diff can say "chart c_7f3a changed".

**Operations**

| Operation | What happens |
|---|---|
| Create | Insert `reports` row + version 1, in one transaction. |
| Edit (UI or NL) | Insert version `n+1` (parent `n`), set `current_version = n+1`, in one transaction. The request carries `base_version`; if it is not the current version the edit is rejected with a conflict (cheap optimistic locking, protects against two open tabs). |
| Undo / restore version `k` | Insert a **new** version `n+1` whose `doc` is a copy of version `k`, `source = 'restore'`. History is never rewritten or truncated. |
| Diff | Structural JSON diff of two docs → human-readable list (chart added/removed/moved, metric/filter/viz changed). `change_summary` is generated from this diff by code, not by the LLM. |
| Delete report | Set `deleted_at`. Hidden from lists; restorable from a "Deleted" view. (Hard purge after N days: later.) |
| Delete chart | A normal edit: new version without that chart. |

**Three things can change a number, and each is tracked differently:**

| What changed | Tracked by | Shown to user as |
|---|---|---|
| The report (what is asked) | `report_versions` | Version history + diff |
| The metric definitions (how it is computed) | `model.yaml` in git + `semantic_hash` on each version | "Metric definitions changed since this version was saved" note |
| The underlying data | Not versioned in MVP | "as of" timestamp on every result |

Exact reproduction of an old number would also need a data snapshot; that is out of scope for the MVP.

### 6.8 Error handling and edge cases

**Principle:** every failure is caught at a named stage, returns a specific message (and suggestions where possible), is logged, and never produces an unverified number. Error response shape:

```json
{
  "status": "rejected",
  "stage": "validate",
  "code": "unknown_dimension",
  "message": "I don't have a dimension called 'country'. Did you mean 'region'?",
  "suggestions": ["region"]
}
```

| Case | Where caught | Behaviour |
|---|---|---|
| **Schema** | | |
| Table/column in `model.yaml` missing from `data.db` | Startup / on DB change | Affected metrics and dimensions marked *unavailable* with the reason (e.g. "`orders.amount` not found"); the rest work; banner in UI. `STRICT_SCHEMA=true` fails startup instead. |
| `data.db` replaced or altered while running | File mtime check before each query | Re-introspect and re-check, then continue. |
| Derived table SQL broken | Startup (`EXPLAIN`) | That derived table and everything depending on it marked unavailable. |
| **Understanding (LLM)** | | |
| User asks for something not in the semantic layer ("NPS by region") | LLM → `unsupported` | Say it isn't available; list closest metrics; log it as a candidate new metric. |
| Ambiguous request ("show sales") | LLM → `clarify` | Ask one question with options ("revenue or order count?"). |
| LLM outputs an unknown name or invalid spec | JSON schema + validator | Send the validator's error back to the LLM **once** to repair; if still invalid, show the error with suggestions. |
| LLM picks a valid but wrong metric/filter | User, via interpretation echo | User corrects in chat ("no, I meant order count") → update flow. A 👎 button logs the case for the golden set. |
| LLM timeout / API down | LLM client | Clear message; UI CRUD and saved reports keep working. |
| Prompt injection inside data values (sampled dimension values) | Design | LLM output is limited to a spec of known names; it cannot run SQL or reach the DB. |
| **Query generation** | | |
| Metric × dimension with no join path, or only a fan-out path | Validator | Rejected: "revenue can't be split by tag without double counting". |
| Invalid time range (end before start, future-only) | Validator | Rejected with the resolved dates shown. |
| Compiled SQL fails parse/`EXPLAIN` | SQL Guard | Never expected (compiler is deterministic) → error card, logged as a **bug** with the spec, so it becomes a compiler test. |
| **Execution** | | |
| Query exceeds 10 s | Executor | Cancelled; suggest a coarser grain or shorter range. |
| Too many rows | Compiler `LIMIT` + executor | Truncated with a visible "showing first N rows" note. |
| SQLite error (locked, corrupt file) | Executor | Error card with the SQLite message; logged. |
| **Results** | | |
| No rows | Result checks | "No data for 2026-09-01 → 2026-12-01 with these filters" — shown as *no data*, never as 0. |
| NULL metric, divide by zero | Compiler (`NULLIF`) + checks | Shown as "—" with a note, not 0. |
| Group sums ≠ total (additive metrics) | Reconciliation check | Warning badge on the chart, logged as a likely bug. |
| Share > 100%, duplicate group keys | Result checks | Warning badge. |
| Rows with no matching dimension value | Compiler (`LEFT JOIN`) | Shown as an `(unknown)` group, not dropped. |
| **Saved reports** | | |
| Saved chart references a metric that was renamed | Semantic layer `aliases:` | Old name resolves to the new one; next save stores the new name. |
| Saved chart references a metric that was removed | Validator on open | That chart shows an error card naming the missing metric; other charts render. |
| Spec in old JSON format | Spec-format upgrader | Upgraded on read (§6.6). |
| Edit based on a stale version | Report service | Conflict error; UI reloads the latest version. |
| Accidental delete | Soft delete | Restorable. |

**How the three kinds of "wrong query" are handled**

1. **Invalid query** (bad names, impossible joins, bad SQL): caught automatically by the schema, validator and guard before anything runs.
2. **Valid query, wrong meaning** (misunderstood question): cannot be caught automatically in every case, so the app makes it visible (interpretation echo + SQL), easy to fix (correct it in chat), and measured (golden set, 👎 feedback).
3. **Right spec, wrong SQL** (compiler bug): compiler snapshot tests, metric tests against hand-computed values, and the runtime reconciliation check.

### 6.9 API (MVP)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/chat` | `{text, context: {report_id?, chart_id?}}` → `{action, result?, clarification?, error?}` |
| `POST` | `/api/query` | Run a query spec directly → data + SQL + interpretation + warnings |
| `GET` | `/api/metrics` | Metric & dimension catalog (incl. unavailable ones + reason) |
| `GET` | `/api/schema` | Introspected data-source schema |
| `GET/POST` | `/api/reports` | List (`?deleted=true` for trash) / create |
| `GET` | `/api/reports/{id}` | Current version document |
| `PUT` | `/api/reports/{id}` | Save a new version: `{base_version, doc, prompt?}` |
| `DELETE` | `/api/reports/{id}` | Soft delete |
| `POST` | `/api/reports/{id}/undelete` | Restore a deleted report |
| `GET` | `/api/reports/{id}/data` | Run every chart of the current version; per-chart result or error |
| `GET` | `/api/reports/{id}/versions` | Version list (number, source, summary, time) |
| `GET` | `/api/reports/{id}/versions/{v}` | One version's document |
| `POST` | `/api/reports/{id}/versions/{v}/restore` | Restore as a new version |
| `GET` | `/api/reports/{id}/diff?from=&to=` | Human-readable diff of two versions |
| `GET` | `/api/reports/{id}/charts/{chart_id}/csv` | Download one chart's result |

### 6.10 Project layout

```
llm_bi_tool/
├── pyproject.toml          # uv-managed
├── uv.lock
├── .env.example            # LLM_API_KEY, DATA_DB_PATH, APP_DB_PATH, TZ, STRICT_SCHEMA
├── doc/
│   └── spec.md
├── semantic/
│   └── model.yaml
├── src/llm_bi/
│   ├── main.py             # FastAPI app, static mount
│   ├── api/                # routes
│   ├── nl/                 # orchestrator, prompts, LLM client, action schema
│   ├── semantic/           # loader, schema check, validator
│   ├── sql/                # compiler, transforms, guard, executor
│   ├── store/              # reports + versions + query_log repository, diff
│   │   ├── migrations/     # 0001_init.sql, …
│   │   └── spec_upgrades.py
│   └── checks.py           # result checks incl. reconciliation
├── static/
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── vendor/chart.umd.js
├── scripts/
│   └── seed_sample_db.py
└── tests/
    ├── fixtures/           # tiny fixture DB
    ├── test_metrics.py     # hand-computed expected values
    ├── test_compiler.py    # spec → SQL snapshots
    ├── test_validator.py   # §6.3.6
    ├── test_guard.py
    ├── test_versions.py
    └── golden/nl_cases.yaml  # NL → expected spec (run with real LLM, opt-in)
```

### 6.11 Dependencies (MVP)

| Package | Why |
|---|---|
| `fastapi`, `uvicorn` | HTTP API + static serving |
| `pydantic` | Query spec / action schemas (also used to generate the LLM JSON schema) |
| `pyyaml` | Semantic layer |
| `sqlglot` | SQL parsing in the guard |
| `anthropic` | LLM client (behind an interface) |
| `pytest` (dev) | Tests |

SQLite access uses the standard-library `sqlite3`. Frontend: vendored Chart.js only.

Run: `uv sync && uv run python scripts/seed_sample_db.py && uv run uvicorn llm_bi.main:app --reload`.

---

## 7. Milestones

| # | Milestone | Done when |
|---|---|---|
| M1 | Data + semantic layer | Sample DB seeded; `model.yaml` (incl. one derived table) loads and checks against schema; metric unit tests pass. |
| M2 | Compiler + guard + executor | `/api/query` returns correct numbers for hand-written specs; compiler snapshot tests and reconciliation check pass. |
| M3 | Reports + versions (UI only) | Can build, save, reopen, edit, undo, diff, delete and restore reports via buttons. |
| M4 | NL layer | `/api/chat` handles all intents incl. clarify/unsupported and repair retry; interpretation echo shown; golden set ≥ 90%. |
| M5 | Polish | CSV export, transforms (period-over-period, % of total), query log viewer, README. |

---

## 8. Risks & Open Questions

| Risk / question | Mitigation / decision needed |
|---|---|
| Semantic layer can't express a question users ask. | Return `unsupported` + suggest closest metrics; log it; add metrics/derived tables based on the log. Raw-SQL mode is a later option. |
| LLM picks a plausible but wrong metric (e.g. `order_count` vs `customer_count`). | Interpretation echo, clear metric descriptions, golden tests, clarify when unsure. |
| Relative dates / timezone ambiguity ("last week" = Mon–Sun?). | Fixed, documented conventions (ISO weeks, configured TZ); resolved range always shown. |
| Semantic layer grows hard to maintain. | Keep it in git with tests; consider adopting dbt MetricFlow / Cube if it outgrows a single YAML file. |
| Who maintains `model.yaml`? | Open: developer-edited for MVP; a metric editor UI later. |
| Which LLM model / budget? | Default to a Claude model via config; measure golden-set accuracy and latency before choosing. |
| Single-user assumption. | Acceptable for MVP; add auth + `owner` columns later. |

## 9. Later (post-MVP backlog)
- Additional data sources (Postgres, DuckDB, BigQuery) via a `DataSource` interface.
- Raw-SQL mode for questions the semantic layer can't express: LLM-written SQL, clearly labelled *unverified*, still passes the SQL Guard, and needs user review before saving.
- More transforms: cumulative, rank, moving average.
- Result cache and pre-aggregated tables.
- Metric editor UI.
- Auth, multi-user, sharing.
- Scheduled reports & alerts.
- Dashboard filters, drill-down.
- LLM-written summaries of results ("revenue grew 12% MoM, driven by North").
