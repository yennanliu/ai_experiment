-- app.db schema v1 (tech design §3.7, §6, §7).

CREATE TABLE semantic_models (
  hash       TEXT PRIMARY KEY,   -- sha256 of the merged, normalized model
  version    INTEGER,            -- the model file's `version:` field
  content    TEXT NOT NULL,      -- merged YAML
  loaded_at  TEXT NOT NULL       -- first time this app saw it
);

CREATE TABLE reports (
  id              INTEGER PRIMARY KEY,
  name            TEXT NOT NULL,
  current_version INTEGER NOT NULL,
  deleted_at      TEXT,          -- soft delete; NULL = active
  created_at      TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
CREATE UNIQUE INDEX reports_active_name ON reports(name) WHERE deleted_at IS NULL;

CREATE TABLE report_versions (
  report_id       INTEGER NOT NULL REFERENCES reports(id),
  version         INTEGER NOT NULL,
  parent_version  INTEGER,
  doc             TEXT NOT NULL,
  spec_format     INTEGER NOT NULL,
  semantic_hash   TEXT NOT NULL REFERENCES semantic_models(hash),
  source          TEXT NOT NULL CHECK (source IN ('ui', 'nl', 'restore', 'upgrade')),
  prompt          TEXT,
  change_summary  TEXT,
  created_at      TEXT NOT NULL,
  PRIMARY KEY (report_id, version)
);

CREATE TABLE query_log (
  id          INTEGER PRIMARY KEY,
  ts          TEXT NOT NULL,
  user_text   TEXT,
  intent      TEXT,
  query_spec  TEXT,
  sql_text    TEXT,
  duration_ms INTEGER,
  row_count   INTEGER,
  status      TEXT,
  error_stage TEXT,
  error_code  TEXT,
  error       TEXT
);
CREATE INDEX query_log_ts ON query_log(ts);
