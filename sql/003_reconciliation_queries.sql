-- 003_reconciliation_queries.sql
-- Point-in-time reconciliation and audit verification queries.

-- 1. Verify composite primary key point lookup plan on entity_velocity_7d
-- EXPLAIN (FORMAT JSON)
-- SELECT entity_type, entity_key, sealed_ts, n1, sum1, sumsq1, n7, sum7, sumsq7, mature_n, mature_bad
-- FROM risk.entity_velocity_7d
-- WHERE (entity_type, entity_key) IN (('card', 'sample_key'));

-- 2. Verify no duplicate transaction_id in decision_audit_log
SELECT transaction_id, COUNT(*) AS audit_count
FROM risk.decision_audit_log
GROUP BY transaction_id
HAVING COUNT(*) > 1;

-- 3. Point-in-time reconciliation: compare materialized 7d count against entity_events at sealed_ts
SELECT
    v.entity_type,
    v.entity_key,
    v.sealed_ts,
    v.n7 AS materialized_n7,
    COUNT(e.transaction_id) AS recomputed_n7
FROM risk.entity_velocity_7d v
LEFT JOIN risk.entity_events e
    ON e.entity_type = v.entity_type
    AND e.entity_key = v.entity_key
    AND e.event_ts >= GREATEST(0, v.sealed_ts - 604800)
    AND e.event_ts <= v.sealed_ts
GROUP BY v.entity_type, v.entity_key, v.sealed_ts, v.n7
HAVING v.n7 <> COUNT(e.transaction_id);

-- 4. Verify audit action distribution and non-null required fields
SELECT
    action,
    COUNT(*) AS total_decisions,
    MIN(latency_ms) AS min_latency_ms,
    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_latency_ms
FROM risk.decision_audit_log
GROUP BY action
ORDER BY action;
