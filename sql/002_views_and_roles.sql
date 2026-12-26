-- 002_views_and_roles.sql
-- Least-privilege read-only evidence view for the AI Case Copilot and database roles.

CREATE OR REPLACE VIEW risk.v_copilot_case_evidence AS
SELECT
    trace_id,
    bundle_version,
    policy_version,
    evidence_digest,
    score,
    calibrated_pd,
    rules_hit,
    shap_top3,
    action,
    feature_asof,
    evidence_snapshot,
    allowed_scopes,
    created_at
FROM risk.decision_audit_log;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'risk_api_role') THEN
        CREATE ROLE risk_api_role NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'risk_copilot_role') THEN
        CREATE ROLE risk_copilot_role NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'risk_replayer_role') THEN
        CREATE ROLE risk_replayer_role NOLOGIN;
    END IF;
EXCEPTION
    WHEN insufficient_privilege THEN
        RAISE NOTICE 'Skipping role creation due to non-superuser privileges.';
END $$;

DO $$
BEGIN
    GRANT USAGE ON SCHEMA risk TO risk_api_role, risk_copilot_role, risk_replayer_role;

    -- API role: velocity lookup/update, raw transaction insert, audit/request logging; NO label_events read
    GRANT SELECT, INSERT, UPDATE ON risk.raw_transactions TO risk_api_role;
    GRANT SELECT, INSERT, UPDATE ON risk.entity_velocity_7d TO risk_api_role;
    GRANT SELECT, INSERT ON risk.entity_events TO risk_api_role;
    GRANT SELECT, UPDATE ON risk.watermark_state TO risk_api_role;
    GRANT SELECT, INSERT, UPDATE ON risk.decision_audit_log TO risk_api_role;
    GRANT SELECT, INSERT ON risk.request_log TO risk_api_role;
    GRANT USAGE, SELECT ON SEQUENCE risk.request_log_id_seq TO risk_api_role;
    REVOKE ALL ON risk.label_events FROM risk_api_role;

    -- Copilot role: strictly read-only on sanitized evidence view; cannot modify decisions or read raw labels
    GRANT SELECT ON risk.v_copilot_case_evidence TO risk_copilot_role;
    REVOKE ALL ON risk.decision_audit_log FROM risk_copilot_role;
    REVOKE ALL ON risk.label_events FROM risk_copilot_role;
    REVOKE ALL ON risk.raw_transactions FROM risk_copilot_role;

    -- Label replayer role: reads matured labels and updates maturity fields on entity_events/velocity
    GRANT SELECT, INSERT ON risk.label_events TO risk_replayer_role;
    GRANT SELECT, UPDATE ON risk.entity_events TO risk_replayer_role;
    GRANT SELECT, UPDATE ON risk.entity_velocity_7d TO risk_replayer_role;
EXCEPTION
    WHEN insufficient_privilege OR undefined_object THEN
        RAISE NOTICE 'Skipping role grants due to privilege or missing role.';
END $$;
