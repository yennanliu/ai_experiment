# Data Engineering System Design Guide

A practical guide for designing data platforms and pipelines, for interviews and for real systems. Written from the seat of a senior data engineer: Spark, Flink, Kafka, lakehouse table formats, and the three big clouds.

---

## 0. TL;DR: the 7-step framework

| Step | Time (45-min interview) | Output |
|---|---|---|
| 1. Clarify requirements | 5 min | Use cases, consumers, SLAs, freshness, correctness bar |
| 2. Estimate scale | 3 min | Events/s, bytes/day, retention, query QPS |
| 3. Data contract & model | 5 min | Event schema, keys, grain, fact/dim tables |
| 4. High-level architecture | 10 min | Sources → ingest → storage → process → serve diagram |
| 5. Deep dives | 15 min | Exactly-once, late data, skew, backfill, schema evolution |
| 6. Ops: quality, lineage, cost | 5 min | DQ checks, monitoring, alerting, cost levers |
| 7. Trade-offs & evolution | 2 min | What you'd change at 10x, what you'd cut for v1 |

The one rule: **every component you draw must answer "why this and not the alternative?"**

---

## 1. Clarify requirements

### Functional questions
- **Who consumes the data?** BI dashboards, ML features, operational APIs, finance/regulatory reports, reverse ETL.
- **What questions must be answered?** Drives grain, keys and aggregates.
- **Sources?** OLTP DBs (CDC), app/clickstream events, third-party APIs, files (SFTP/S3), IoT.
- **Need history?** Point-in-time correctness (SCD2, time travel) or latest state only.
- **Mutations?** Do upstream records get updated or deleted (GDPR right-to-be-forgotten)?

### Non-functional questions
| Dimension | Ask | Typical answers drive… |
|---|---|---|
| Freshness | Seconds, minutes, hourly, daily? | Stream vs micro-batch vs batch |
| Correctness | Approximate ok, or must reconcile to the cent? | Exactly-once, reconciliation jobs |
| Volume | Events/s peak vs avg, payload size | Partitions, cluster sizing |
| Retention | Raw: 30d? 7y? | Tiered storage, compaction |
| Query pattern | Ad-hoc scans vs point lookups vs aggregates | OLAP store vs KV vs warehouse |
| Availability | Can the dashboard be stale 1h? | Replay strategy, multi-AZ |
| Compliance | PII, GDPR, SOX, HIPAA, data residency | Encryption, masking, deletion |
| Cost | Budget ceiling? | Spot, storage class, compute model |

**Freshness is the most important question.** It splits the design space more than anything else.

---

## 2. Back-of-envelope estimation

Memorize these:

| Fact | Value |
|---|---|
| Seconds/day | ~86,400 ≈ 10^5 |
| 1M events/day | ~12 events/s avg |
| 1B events/day | ~12K events/s avg (plan peak at 3–5x) |
| Parquet compression vs JSON | 5–10x smaller |
| Kafka partition throughput (safe) | ~10 MB/s write per partition |
| Target file size in lake | 128 MB – 1 GB |
| Spark partition target | 100–200 MB per task |

**Worked example: clickstream, 2B events/day, 1 KB each**
- Raw: 2 TB/day JSON → ~300 GB/day Parquet.
- Avg 23K events/s, peak ~100K/s → ~100 MB/s peak → Kafka ≥ 10–20 partitions (pick 48–64 for headroom and consumer parallelism).
- 1 year raw Parquet ≈ 110 TB → object storage, lifecycle to cold tier after 90 days.
- Kafka retention 7 days ≈ 14 TB × replication 3 = 42 TB (or use tiered storage).

---

## 3. Reference architectures

### 3.1 The canonical layers

```
Sources ──► Ingestion ──► Raw/Bronze ──► Clean/Silver ──► Curated/Gold ──► Serving
 (DB,       (CDC, Kafka,   (immutable,    (deduped,        (facts/dims,     (Warehouse,
 events,     batch pull)    append-only)   typed, joined)   aggregates)      OLAP, KV, API)
 files, API)
                         ▲──────── Orchestration · Catalog · DQ · Lineage · Security ────────▲
```

### 3.2 Lambda vs Kappa vs Lakehouse

| Pattern | Idea | Pros | Cons | Use when |
|---|---|---|---|---|
| **Lambda** | Batch layer (truth) + speed layer (approx), merged at serve | Batch fixes stream errors | Two codebases, logic drift | Legacy; strict batch-corrected numbers |
| **Kappa** | Single streaming pipeline; reprocess by replaying log | One codebase | Replay of long history is slow/costly; needs long retention | Event-driven products, real-time first |
| **Lakehouse (Medallion)** | Open table format on object storage, batch + streaming writes to the same tables | ACID, time travel, one copy of data, engine-agnostic | Compaction/maintenance ops | Default modern choice |
| **Streaming lakehouse** | Flink/Spark Streaming writes Iceberg/Delta/Paimon continuously; batch reads same tables | Minute-level freshness, unified | Small-file pressure, commit contention | Near-real-time analytics |

**Default answer in 2026:** Kafka (or managed equivalent) + Flink/Spark Structured Streaming + Iceberg/Delta on object storage + a warehouse/query engine on top. Add an OLAP store (Druid/Pinot/ClickHouse) only when you need sub-second, high-concurrency queries on fresh data.

### 3.3 Data mesh vs centralized platform
- **Centralized:** one platform team owns pipelines. Fast to start, becomes a bottleneck.
- **Mesh:** domains own data products; platform team provides self-serve infra, contracts and governance. Needs org maturity; mention it for "large org with many domains" prompts.

---

## 4. Ingestion

### 4.1 Patterns
| Pattern | Tools | Notes |
|---|---|---|
| **CDC from OLTP** | Debezium → Kafka, AWS DMS, GCP Datastream, Fivetran | Reads binlog/WAL, no load on primary; captures deletes; needs snapshot + streaming handoff |
| **Event streaming** | Kafka, Kinesis, Pub/Sub, Event Hubs | Producer SDK with schema registry |
| **Batch pull** | Airflow + custom, Airbyte, Fivetran | APIs, SaaS; respect rate limits, incremental cursor |
| **File drop** | S3/GCS events → Lambda/Cloud Functions → queue | Use manifest files; never process half-written files |
| **Query-based incremental** | `WHERE updated_at > :watermark` | Misses hard deletes, clock skew issues; CDC is better |

### 4.2 Kafka design checklist
- **Partition key** = the entity you need ordering for (user_id, order_id). Ordering is only per partition.
- **Hot keys** → salt the key or split heavy hitters to a dedicated topic.
- `acks=all`, `min.insync.replicas=2`, RF=3, idempotent producer on.
- **Schema registry** (Avro/Protobuf) with BACKWARD compatibility by default.
- **Retention**: long enough to replay the max recovery window (7d typical; tiered storage for months).
- **DLQ** for poison messages, with an alert and a replay tool.
- Compacted topics for changelog/latest-state (e.g., dimension tables for stream joins).

### 4.3 Data contracts
Define at the source: schema, owner, semantics of each field, SLA, PII tags, allowed evolutions. Enforce in CI (producer) and at ingest (schema registry, rejection to DLQ). This prevents 80% of "pipeline broke" incidents.

---

## 5. Storage

### 5.1 File formats
| Format | Type | Use |
|---|---|---|
| Parquet | Columnar | Default for analytics |
| ORC | Columnar | Hive-heavy stacks |
| Avro | Row, schema'd | Kafka messages, write-heavy landing |
| JSON/CSV | Row, text | Only at the edge; convert ASAP |

### 5.2 Open table formats
| | Iceberg | Delta Lake | Hudi | Paimon |
|---|---|---|---|---|
| Strength | Engine-neutral, hidden partitioning, partition evolution | Best Spark/Databricks integration, Liquid Clustering | Upsert-heavy, record-level index | Streaming-first LSM, Flink-native |
| Upserts | MERGE (COW/MOR) | MERGE (COW, deletion vectors) | MOR native | Native primary-key tables |
| Ecosystem | Snowflake, BigQuery, Athena, Trino, Flink, Spark | Spark, Databricks, growing (UniForm) | Spark, Flink | Flink, Spark |

All give you: ACID commits, snapshot isolation, time travel, schema evolution. **Pick Iceberg for multi-engine, Delta on Databricks.**

**Maintenance you must mention:** compaction (small files), snapshot expiry, orphan file cleanup, sort/z-order/clustering, manifest rewrite.

### 5.3 Partitioning and layout
- Partition by the **most common filter with low-moderate cardinality**: usually `event_date` (maybe `+ region`).
- Never partition by high-cardinality columns (user_id) → millions of tiny files.
- Use **clustering/sort/Z-order** within partitions for secondary filters.
- Target 128 MB – 1 GB files.

### 5.4 Serving stores
| Need | Store |
|---|---|
| Ad-hoc SQL, BI, large scans | Snowflake, BigQuery, Redshift, Databricks SQL, Trino/Athena |
| Sub-second aggregates on fresh data, high concurrency | Pinot, Druid, ClickHouse, StarRocks |
| Point lookups by key (features, profiles) | DynamoDB, Bigtable, Cassandra, Redis |
| Search / logs | Elasticsearch / OpenSearch |
| Vectors (RAG, similarity) | pgvector, OpenSearch, managed vector DBs |

---

## 6. Processing

### 6.1 Batch vs streaming decision
```
Freshness need ≥ 1 hour and data arrives in bulk?  → Batch (Spark / warehouse SQL / dbt)
Freshness 1–15 min?                                → Micro-batch (Spark Structured Streaming, scheduled incremental)
Freshness < 1 min, per-event logic, CEP, alerts?   → Streaming (Flink, Kafka Streams)
```
Streaming costs more to operate. Don't stream what nobody reads more than daily.

### 6.2 Spark essentials
- **Execution:** Driver → jobs → stages (split at shuffles) → tasks (one per partition).
- **Narrow vs wide transformations:** wide (groupBy, join, distinct) cause shuffles; minimize them.
- **AQE (on by default since 3.2):** coalesces shuffle partitions, switches to broadcast joins, splits skewed partitions.
- **Joins:** broadcast hash (small side < ~10–100 MB) > sort-merge (large-large) > shuffle hash. Bucketing pre-shuffles repeated joins.
- **Skew fixes:** AQE skew join, salting hot keys, isolate heavy keys and union, two-stage aggregation.
- **Memory:** executor memory = storage + execution (unified); OOM → more partitions, smaller cores per executor (4–5), avoid `collect()`, avoid Python UDFs (use built-ins or pandas UDFs / Arrow).
- **Small files on write:** `repartition` by partition column before write, or table-format compaction / optimized writes.
- **Caching:** only when a DataFrame is reused multiple times; unpersist after.

### 6.3 Flink essentials
- **Model:** true per-event streaming, operators with keyed state.
- **State backends:** HashMap (in-memory, small state) vs RocksDB (large state, incremental checkpoints). Disaggregated state (Flink 2.x, ForSt) for cloud-native large state.
- **Checkpoints** (Chandy-Lamport barriers) → consistent snapshots of state + source offsets. **Savepoints** for upgrades/rescaling.
- **Exactly-once end to end** = replayable source + checkpointed state + transactional/idempotent sink (2PC Kafka sink, Iceberg commit on checkpoint).
- **Time:** event time + watermarks (`maxOutOfOrderness`), allowed lateness, side outputs for late data.
- **Windows:** tumbling, sliding, session; plus interval joins, temporal joins (versioned dimension tables), CEP.
- **Backpressure:** credit-based flow control; diagnose with backpressure UI / busy-time metrics; fix by scaling the slow operator, fixing skew, async I/O for external lookups.
- **State TTL** to bound state growth. Unbounded state is the #1 Flink production issue.

### 6.4 Spark Structured Streaming vs Flink
| | Spark SS | Flink |
|---|---|---|
| Latency | ~100 ms–seconds (micro-batch); real-time mode emerging | ms |
| State | RocksDB state store, transformWithState | Very mature, large-state proven |
| Event-time / CEP | Good / limited | Excellent / native CEP |
| Team fit | Already on Spark/Databricks | Streaming-heavy, low latency |

### 6.5 SQL transformation layer
dbt (or SQLMesh) on top of warehouse/lakehouse for the Silver → Gold modeling: version control, tests, docs, lineage, incremental models. Spark/Flink for heavy or streaming logic; dbt for business logic most analysts can read.

---

## 7. Correctness deep dives (where seniors win interviews)

### 7.1 Delivery semantics
- **At-most-once:** may lose data. Rarely acceptable.
- **At-least-once:** may duplicate. Make it effectively-once via **idempotent sinks**.
- **Exactly-once:** transactions across source offsets + state + sink. Costs latency (commits on checkpoint).

**Idempotency techniques:** deterministic event IDs + dedup (stateful within a window, or MERGE on key), upsert by primary key, overwrite-by-partition in batch (`INSERT OVERWRITE` the date partition).

### 7.2 Late and out-of-order data
- Use **event time**, not processing time, for business metrics.
- Watermark = "I believe I've seen all events ≤ T". Trade-off: bigger delay = more complete, less fresh.
- Late events: drop + count, side-output to a correction path, or update results (retractions / upsert sink).
- Batch side: reprocess a sliding window of partitions (e.g., re-run last 3 days daily) to absorb late arrivals.

### 7.3 Deduplication
- Stream: keyed state on event_id with TTL ≥ max duplicate delay.
- Batch: `ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY ingest_ts DESC) = 1`, or MERGE.

### 7.4 Backfills and reprocessing
- Pipelines must be **parameterized by time range** and **idempotent** so a backfill is just a re-run.
- Write to a shadow table/branch (Iceberg branches, Delta clones), validate, then swap.
- Throttle backfills so they don't starve production workloads; separate compute pool.
- Streaming reprocess: replay from Kafka (or from lake bronze as a bounded source) with a new job, then cut over.

### 7.5 Schema evolution
- Additive changes (new nullable column): safe everywhere.
- Renames/type changes: breaking; do expand-migrate-contract (add new, dual-write, migrate readers, drop old).
- Registry compatibility mode + table-format schema evolution + contract tests in producer CI.

### 7.6 Joins in streaming
| Join | Approach |
|---|---|
| Stream ↔ static/slow dim | Broadcast state, lookup with async I/O + cache, or temporal join on CDC changelog |
| Stream ↔ stream | Interval/window join with bounded state (both sides buffered within time bound) |
| Need point-in-time correct dim | Temporal (versioned) join on event time |

### 7.7 Deletes and GDPR
- Keep PII in separate, keyed tables; join by surrogate key.
- Crypto-shredding: encrypt per-user, delete the key to "forget".
- Table formats: `DELETE`/`MERGE` then expire snapshots so old files are physically removed.
- Propagate deletes downstream via CDC tombstones.

---

## 8. Data modeling

### 8.1 Approaches
| Approach | When |
|---|---|
| **Kimball star schema** (facts + conformed dims) | BI and analytics; default for Gold |
| **One Big Table (OBT) / wide denormalized** | Columnar engines, dashboard performance, ML features |
| **Data Vault 2.0** (hubs, links, satellites) | Many sources, auditability, frequent source change; as an integration layer, then star on top |
| **3NF / Inmon** | Enterprise integration layer, rarely the analytics serving layer now |
| **Activity schema / event tables** | Product analytics on event streams |

### 8.2 Fact table types
- **Transaction:** one row per event (order line). Most common.
- **Periodic snapshot:** state at regular intervals (daily account balance).
- **Accumulating snapshot:** one row per process instance updated through milestones (order placed → shipped → delivered).
- **Factless:** events with no measures (attendance, eligibility).

Always state the **grain** first: "one row per order line per day".

### 8.3 Slowly changing dimensions
| Type | Behavior |
|---|---|
| SCD0 | Never change |
| SCD1 | Overwrite (no history) |
| SCD2 | New row per change with `valid_from`, `valid_to`, `is_current`; surrogate key |
| SCD3 | Previous-value column |
| SCD4/6 | History table / hybrid |

SCD2 from CDC: MERGE that closes the current row and inserts the new version; or derive history from the immutable bronze changelog (rebuildable).

### 8.4 Metrics layer
Define metrics once (semantic layer: dbt Semantic Layer/MetricFlow, Cube, LookML) so "revenue" means the same thing in every dashboard and in AI/LLM agents querying data.

---

## 9. Orchestration

| Tool | Notes |
|---|---|
| Airflow (MWAA, Cloud Composer, Astronomer) | Industry default; DAGs of tasks; use for scheduling, not heavy compute |
| Dagster | Asset-centric, strong lineage/typing, good dev experience |
| Prefect | Pythonic, dynamic flows |
| Cloud-native | Step Functions, Workflows, ADF, Databricks Workflows |

Design principles:
- Tasks idempotent and retryable, keyed by logical date.
- **Data-aware scheduling** (dataset/asset triggers, sensors on table commits) over fixed cron chains.
- SLAs/alerts on lateness, not just failure.
- Keep business logic out of DAG files; DAGs call jobs.

---

## 10. Data quality, observability, lineage

### Data quality
- **Checks:** schema, not-null, uniqueness, referential integrity, accepted values, freshness, volume (row count vs. expected), distribution drift.
- **Tools:** dbt tests, Great Expectations / Soda, Deequ (Spark), Monte Carlo-style anomaly detection.
- **Write-Audit-Publish (WAP):** write to a branch/staging, run checks, publish atomically only if they pass. Iceberg branches and Delta make this cheap.
- **Reconciliation:** source-vs-target counts and sums, especially for finance.

### Observability
- Pipeline: job duration, lag (Kafka consumer lag, Flink checkpoint duration, watermark delay), failure rate.
- Data: freshness per table, row counts, null rates.
- Alert on SLA breach to the owning team; route via on-call.

### Lineage and catalog
- OpenLineage / Marquez, Unity Catalog, AWS Glue / DataZone, Dataplex, Microsoft Purview, DataHub, Atlan.
- Column-level lineage for impact analysis and PII propagation.

---

## 11. Security and governance
- Encryption at rest (KMS) and in transit (TLS).
- IAM least privilege; workload identities, no long-lived keys.
- Fine-grained access: row/column-level security, dynamic masking, tag-based policies (Lake Formation, Unity Catalog, BigQuery policy tags, Snowflake masking).
- PII classification at ingest, tags propagate via lineage.
- Audit logs on data access.
- Network: private endpoints/VPC, no public buckets.
- Data residency: region-pinned storage and processing.

---

## 12. Cost optimization
| Lever | How |
|---|---|
| Storage | Columnar + compression, lifecycle to cold tiers, expire snapshots, drop unused tables |
| Scan reduction | Partition pruning, clustering, column pruning, materialized aggregates |
| Compute | Autoscaling, spot/preemptible for batch, serverless for spiky, right-size, auto-terminate clusters |
| Streaming | Don't stream what's consumed daily; tune parallelism to actual lag |
| Warehouse | Warehouse size/auto-suspend (Snowflake), slots/reservations vs on-demand (BigQuery), query tagging & chargeback |
| Egress | Keep compute in the same region as data |

Mention **FinOps tagging and per-team chargeback** for platform-scale designs.

---

## 13. Cloud service mapping

| Capability | AWS | GCP | Azure | Vendor-neutral |
|---|---|---|---|---|
| Object storage | S3 | GCS | ADLS Gen2 | MinIO |
| Streaming log | Kinesis, MSK | Pub/Sub, Managed Kafka | Event Hubs | Kafka, Confluent, Redpanda |
| CDC | DMS | Datastream | ADF / Debezium | Debezium, Fivetran |
| Batch Spark | EMR, Glue | Dataproc | HDInsight, Synapse Spark, Fabric | Databricks |
| Stream processing | Managed Service for Apache Flink, Kinesis Analytics | Dataflow (Beam), Dataproc Flink | Stream Analytics, HDInsight Flink | Flink, Confluent Flink |
| Warehouse | Redshift | BigQuery | Synapse, Fabric Warehouse | Snowflake, Databricks SQL |
| Query on lake | Athena | BigQuery (BigLake) | Synapse serverless | Trino, Starburst |
| Catalog | Glue Data Catalog, S3 Tables | Dataplex, BigLake metastore | Purview, OneLake | Unity Catalog, Polaris, Nessie |
| Orchestration | MWAA, Step Functions | Cloud Composer, Workflows | ADF, Fabric Data Factory | Airflow, Dagster |
| KV serving | DynamoDB | Bigtable, Firestore | Cosmos DB | Cassandra, Redis |
| Governance | Lake Formation, DataZone | Dataplex, policy tags | Purview | Unity Catalog |

---

## 14. Classic design prompts (sketches)

### 14.1 Real-time clickstream analytics dashboard
**Req:** 2B events/day, dashboards < 1 min fresh, ad-hoc historical analysis.
```
App/Web SDK ─► Collector API (stateless, autoscale) ─► Kafka (key=session_id)
                                                       ├─► Flink: dedup, enrich (geo, user dim via temporal join),
                                                       │       sessionize (session windows), 1-min aggregates
                                                       │       ├─► Pinot/ClickHouse (real-time dashboards)
                                                       │       └─► Iceberg silver (events), gold (aggregates)
                                                       └─► Iceberg bronze (raw, via Kafka Connect / Flink)
Iceberg ─► Trino/Snowflake/BigQuery (ad-hoc) ; daily Spark job recomputes D-1..D-3 for late data
```
**Deep dives:** bot filtering, session window gap, late data reconciliation, hot keys (anonymous users), schema registry.

### 14.2 OLTP → lakehouse via CDC
**Req:** Replicate 500 Postgres tables to analytics with < 15 min latency, preserve history, handle deletes.
```
Postgres ─► Debezium ─► Kafka (topic/table, key=PK) ─► Spark SS / Flink
            ─► bronze: append changelog (op, before, after, lsn, ts)
            ─► silver: MERGE INTO by PK ordered by lsn (latest state), + SCD2 history table
```
**Deep dives:** initial snapshot + streaming handoff, ordering per PK (partition by PK), out-of-order via LSN, schema changes (DDL), merge cost → MOR + periodic compaction, small tables batched together.

### 14.3 Real-time fraud detection
**Req:** Score transactions in < 200 ms; features over last 5 min / 1 h / 30 d.
```
Payments ─► Kafka ─► Flink (keyed by card_id): sliding-window features, velocity, CEP rules
                    ─► Online feature store (Redis/DynamoDB)
Scoring service: reads features + model ─► decision ─► Kafka (decisions) ─► lake for training
Batch: Spark computes 30-day features ─► offline store (Iceberg) + backfill online store
```
**Deep dives:** online/offline feature consistency (point-in-time joins for training), state size + TTL, exactly-once for decisions, model rollout, fallback when feature store is slow.

### 14.4 Ads attribution / billing (correctness-critical)
**Req:** Join impressions and clicks (and conversions up to 7 days later), bill advertisers exactly.
- Streaming interval join (click within 30 min of impression) for real-time pacing (approximate ok).
- Batch daily job as **source of truth** for billing (Lambda-style is justified here), dedup by impression_id, reconcile counts with ad server logs.
- Late conversions: attribution window recompute; publish versioned, immutable billing snapshots.

### 14.5 Metrics/KPI platform for the company
- Bronze/Silver/Gold lakehouse, dbt models, semantic layer for metric definitions, data contracts per domain, WAP + DQ gates, catalog + lineage, row-level security, cost chargeback.

### 14.6 IoT telemetry
- Millions of devices, MQTT → Kafka/Kinesis, Flink for windowed aggregates + anomaly alerts, time-series store (or Iceberg partitioned by date/hour with device clustering), downsampling tiers (raw 30d, 1-min 1y, 1-hour forever).

---

## 15. Trade-off cheat sheet

| Decision | Option A | Option B | Rule of thumb |
|---|---|---|---|
| Freshness vs cost | Streaming | Batch | Stream only what's acted on in real time |
| Normalize vs denormalize | Star schema | OBT | Star for flexibility, OBT for dashboard speed |
| COW vs MOR | Copy-on-write | Merge-on-read | COW for read-heavy, MOR for frequent upserts |
| Exactly-once vs throughput | Transactional sink | At-least-once + idempotent | Idempotent sinks are usually simpler and faster |
| Watermark delay | Short | Long | Set from measured lateness distribution (p99) |
| Managed vs self-hosted | Managed services | OSS on K8s | Managed unless scale/cost/control demands otherwise |
| Warehouse vs lakehouse | Snowflake/BQ | Iceberg/Delta + engines | Warehouse for speed to value; lakehouse for openness, multi-engine, ML |
| Partition granularity | Daily | Hourly | Keep files ≥ 128 MB; hourly only at high volume |

---

## 16. Common failure modes (and fixes)

| Symptom | Likely cause | Fix |
|---|---|---|
| One Spark task runs forever | Data skew | AQE skew join, salting, broadcast |
| Lake queries slow, high metadata time | Small files | Compaction, optimized writes, fewer partitions |
| Flink checkpoints time out | Large/unbounded state, backpressure | State TTL, RocksDB incremental, scale, fix skew |
| Kafka consumer lag grows | Under-provisioned consumers, slow sink | More partitions/parallelism, batch writes, async I/O |
| Duplicates in gold | At-least-once + non-idempotent writes | Dedup key, MERGE, overwrite partitions |
| Numbers differ between dashboards | Metric logic duplicated | Semantic layer, conformed dims |
| Pipeline breaks on upstream change | No contract | Schema registry + contract tests in producer CI |
| Backfill takes down prod | Shared compute | Separate pool, throttle, shadow tables |
| Cloud bill spikes | Full scans, idle clusters | Partition pruning, auto-suspend, tagging |

---

## 17. Final checklist before you say "done"

- [ ] Requirements: consumers, freshness, correctness, scale, retention stated
- [ ] Numbers: events/s peak, storage/day, retention cost
- [ ] Schema, keys, grain, and data contract defined
- [ ] Architecture diagram with a reason for every box
- [ ] Ingestion: ordering key, schema registry, DLQ
- [ ] Storage: format, table format, partitioning, compaction
- [ ] Processing: batch/stream choice justified; skew and state addressed
- [ ] Semantics: exactly-once/idempotency, late data, dedup
- [ ] Backfill and reprocessing story
- [ ] Schema evolution and deletes (GDPR)
- [ ] DQ checks, WAP, monitoring, alerting, lineage
- [ ] Security: IAM, encryption, PII masking
- [ ] Cost levers
- [ ] What changes at 10x, and what's cut for v1

---

## 18. Further reading
- *Designing Data-Intensive Applications*, Martin Kleppmann (2nd ed.)
- *The Data Warehouse Toolkit*, Ralph Kimball & Margy Ross
- *Fundamentals of Data Engineering*, Joe Reis & Matt Housley
- *Streaming Systems*, Tyler Akidau et al.
- Apache Iceberg, Delta Lake, Flink and Spark official docs
- Engineering blogs: Netflix, Uber, Airbnb, LinkedIn, Databricks, Confluent
