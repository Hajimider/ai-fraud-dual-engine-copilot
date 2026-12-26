-- 001_schema.sql
-- PostgreSQL 18 core schema for transaction fraud dual-engine decisioning and auditability.

CREATE SCHEMA IF NOT EXISTS risk;

CREATE TABLE IF NOT EXISTS risk.schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS risk.raw_transactions (
    transaction_id BIGINT PRIMARY KEY,
    event_ts BIGINT NOT NULL CHECK (event_ts >= 0),
    transaction_amt NUMERIC(14, 4) NOT NULL CHECK (transaction_amt >= 0),
    card_key TEXT,
    email_key TEXT,
    device_key TEXT,
    addr_key TEXT,
    input_digest TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'demo',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_raw_transactions_event_ts_id
    ON risk.raw_transactions (event_ts, transaction_id);

CREATE TABLE IF NOT EXISTS risk.label_events (
    transaction_id BIGINT PRIMARY KEY REFERENCES risk.raw_transactions (transaction_id) ON DELETE CASCADE,
    is_fraud SMALLINT NOT NULL CHECK (is_fraud IN (0, 1)),
    available_at BIGINT NOT NULL CHECK (available_at >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_label_events_available_at
    ON risk.label_events (available_at, transaction_id);

CREATE TABLE IF NOT EXISTS risk.entity_velocity_7d (
    entity_type TEXT NOT NULL CHECK (entity_type IN ('card', 'email', 'device', 'addr')),
    entity_key TEXT NOT NULL,
    sealed_ts BIGINT NOT NULL DEFAULT -1,
    n1 INTEGER NOT NULL DEFAULT 0 CHECK (n1 >= 0),
    sum1 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sumsq1 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    n7 INTEGER NOT NULL DEFAULT 0 CHECK (n7 >= 0),
    sum7 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    sumsq7 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mature_n INTEGER NOT NULL DEFAULT 0 CHECK (mature_n >= 0),
    mature_bad INTEGER NOT NULL DEFAULT 0 CHECK (mature_bad >= 0),
    pending_ts BIGINT,
    pending_count INTEGER NOT NULL DEFAULT 0 CHECK (pending_count >= 0),
    pending_sum DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pending_sumsq DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    version BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (entity_type, entity_key)
);

CREATE TABLE IF NOT EXISTS risk.entity_events (
    entity_type TEXT NOT NULL CHECK (entity_type IN ('card', 'email', 'device', 'addr')),
    entity_key TEXT NOT NULL,
    event_ts BIGINT NOT NULL CHECK (event_ts >= 0),
    transaction_id BIGINT NOT NULL,
    transaction_amt DOUBLE PRECISION NOT NULL CHECK (transaction_amt >= 0),
    is_fraud SMALLINT CHECK (is_fraud IN (0, 1)),
    available_at BIGINT,
    PRIMARY KEY (entity_type, entity_key, event_ts, transaction_id)
);

CREATE INDEX IF NOT EXISTS idx_entity_events_available
    ON risk.entity_events (entity_type, entity_key, available_at)
    WHERE available_at IS NOT NULL;

CREATE TABLE IF NOT EXISTS risk.watermark_state (
    scope TEXT PRIMARY KEY,
    sealed_ts BIGINT NOT NULL DEFAULT -1,
    pending_ts BIGINT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO risk.watermark_state (scope, sealed_ts, pending_ts)
VALUES ('global', -1, NULL)
ON CONFLICT (scope) DO NOTHING;

CREATE TABLE IF NOT EXISTS risk.decision_audit_log (
    trace_id TEXT PRIMARY KEY,
    transaction_id BIGINT NOT NULL UNIQUE,
    request_digest TEXT NOT NULL,
    bundle_version TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    evidence_digest TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL CHECK (score >= 0.0 AND score <= 1.0),
    calibrated_pd DOUBLE PRECISION NOT NULL CHECK (calibrated_pd >= 0.0 AND calibrated_pd <= 1.0),
    rules_hit JSONB NOT NULL DEFAULT '[]'::jsonb,
    shap_top3 JSONB NOT NULL DEFAULT '[]'::jsonb,
    action TEXT NOT NULL CHECK (action IN ('APPROVE', 'REVIEW', 'REJECT')),
    feature_asof BIGINT NOT NULL CHECK (feature_asof >= 0),
    latency_ms DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0.0),
    total_latency_ms DOUBLE PRECISION,
    evidence_snapshot JSONB NOT NULL,
    response_payload JSONB NOT NULL,
    allowed_scopes TEXT[] NOT NULL DEFAULT ARRAY['default']::TEXT[],
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_decision_audit_action_created
    ON risk.decision_audit_log (action, created_at DESC);

CREATE TABLE IF NOT EXISTS risk.request_log (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    transaction_id BIGINT,
    trace_id TEXT,
    request_digest TEXT,
    http_status INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_request_log_tx_created
    ON risk.request_log (transaction_id, created_at DESC);
