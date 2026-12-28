"""FastAPI contract tests: healthz, idempotency, 409/403/404/422/503, and RFC 6901 tamper defenses."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from fraud.api.app import create_app
from fraud.config import Settings
from fraud.copilot import engine as copilot_engine
from fraud.copilot.engine import CopilotOrchestrator
from fraud.copilot.tools import CaseEvidenceToolset
from fraud.copilot.verifier import (
    CaseInvestigationCard,
    EvidenceItem,
    FindingItem,
    verify_investigation_card,
)
from fraud.store.repository import AuditRecord, InMemoryRiskRepository


def test_healthz_and_score_idempotency_conflict_late_and_rollback(
    test_settings: Settings,
    trained_demo_bundle: tuple,
) -> None:
    bundle, _ = trained_demo_bundle
    repo = InMemoryRiskRepository()

    # Without bundle -> 503
    app_no_bundle = create_app(settings=test_settings, repository=repo, bundle=None)
    c_nb = TestClient(app_no_bundle)
    assert c_nb.get("/healthz").status_code == 503

    # With bundle -> 200
    app = create_app(settings=test_settings, repository=repo, bundle=bundle)
    client = TestClient(app)
    hz = client.get("/healthz")
    assert hz.status_code == 200
    hz_body = hz.json()
    assert hz_body["status"] == "ok"
    assert hz_body["bundle_version"] == bundle.bundle_version
    assert "hash_secret" not in hz.text

    # 422 on label injection & unknown fields & negative/non-finite amount
    for bad_payload in (
        {"transaction_id": 1, "transaction_dt": 1000, "transaction_amt": 50.0, "isFraud": 1},
        {"transaction_id": 1, "transaction_dt": 1000, "transaction_amt": 50.0, "unknown_col": 9},
        {"transaction_id": 1, "transaction_dt": 1000, "transaction_amt": -5.0},
        {"transaction_id": True, "transaction_dt": 1000, "transaction_amt": 10.0},
    ):
        assert client.post("/v1/risk/score", json=bad_payload).status_code == 422

    # Valid scoring request -> 200 & audit parity
    payload = {
        "transaction_id": 50001,
        "transaction_dt": 1_000_000,
        "transaction_amt": 125.50,
        "card1": 1234,
        "p_emaildomain": "gmail.com",
        "device_info": "Windows",
        "addr1": 315,
    }
    r1 = client.post("/v1/risk/score", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert 0.0 <= d1["risk_score"] <= 1.0
    assert 0.0 <= d1["calibrated_pd"] <= 1.0
    assert d1["policy_version"] == bundle.policy_version
    assert len(d1["shap_top3"]) == 3

    # Verify audit matches response
    audit = repo.get_existing_audit(50001)
    assert audit is not None
    assert audit.trace_id == d1["trace_id"]
    assert audit.score == d1["risk_score"]
    assert audit.action == d1["action"]

    # Idempotent retry with identical payload -> exact same trace_id
    r_retry = client.post("/v1/risk/score", json=payload)
    assert r_retry.status_code == 200
    assert r_retry.json() == d1

    # Same transaction_id with different amount -> 409 REQUEST_DIGEST_MISMATCH
    conflict_payload = {**payload, "transaction_amt": 999.99}
    r_conf = client.post("/v1/risk/score", json=conflict_payload)
    assert r_conf.status_code == 409
    assert r_conf.json()["detail"]["code"] == "REQUEST_DIGEST_MISMATCH"

    # Advance watermark to t=1_000_010, then send late event at t=1_000_000 -> 409
    r2 = client.post(
        "/v1/risk/score",
        json={**payload, "transaction_id": 50002, "transaction_dt": 1_000_010},
    )
    assert r2.status_code == 200
    r_late = client.post(
        "/v1/risk/score",
        json={**payload, "transaction_id": 50003, "transaction_dt": 1_000_000},
    )
    assert r_late.status_code == 409
    assert r_late.json()["detail"]["code"] == "LATE_EVENT_BEFORE_SEALED_WATERMARK"

    # Simulated audit write failure -> 503 & rolled back (tx 50004 NOT in audit log)
    repo.fail_next_audit_write = True
    r_fail = client.post(
        "/v1/risk/score",
        json={**payload, "transaction_id": 50004, "transaction_dt": 1_000_020},
    )
    assert r_fail.status_code == 503
    assert repo.get_existing_audit(50004) is None


def test_copilot_auth_403_404_409_and_rfc6901_tamper_defenses(
    test_settings: Settings,
) -> None:
    repo = InMemoryRiskRepository()

    def _seed(trace_id: str, tx_id: int, action: str, scopes: list[str]) -> dict:
        snap = {
            "decision": {
                "trace_id": trace_id,
                "action": action,
                "risk_score": 0.65,
                "calibrated_pd": 0.42,
                "q_score": 0.47,
                "tau": 0.30,
                "transaction_amt": 680.0,
                "policy_version": "pol-test",
                "bundle_version": "bnd-test",
                "feature_asof": 2_000_000,
                "evidence_digest": "dig-" + trace_id,
            },
            "rules": {
                "hard_hits_count": 1 if action == "REJECT" else 0,
                "soft_hits_count": 1,
                "rules_hit": ["R01", "R04"] if action == "REJECT" else ["R04"],
                "triggered_details": [],
                "policy_version": "pol-test",
                "evidence_digest": "dig-" + trace_id,
            },
            "features": {
                "transaction_amt": 680.0,
                "feature_asof": 2_000_000,
                "card": {"missing": False, "n1": 5, "sum1": 1200.0, "n7": 8, "sum7": 1800.0, "z7": 3.1, "z7_valid": True, "mature_n": 12, "mature_rate": 0.30},
                "email": {"missing": False, "n1": 1, "sum1": 680.0, "n7": 2, "sum7": 900.0, "z7": 0.5, "z7_valid": True, "mature_n": 20, "mature_rate": 0.05},
                "device": {"missing": True, "n1": 0, "sum1": 0.0, "n7": 0, "sum7": 0.0, "z7": 0.0, "z7_valid": False, "mature_n": 0, "mature_rate": 0.03},
                "addr": {"missing": False, "n1": 1, "sum1": 680.0, "n7": 1, "sum7": 680.0, "z7": 0.0, "z7_valid": False, "mature_n": 10, "mature_rate": 0.04},
                "evidence_digest": "dig-" + trace_id,
            },
            "contributions": {
                "base_value": -3.0,
                "shap_top3": [
                    {"feature": "card_mature_rate", "contribution": 1.85, "feature_value": 0.3, "direction": "increases_risk", "unit": "log_odds"}
                ],
                "unit": "log_odds",
                "evidence_digest": "dig-" + trace_id,
            },
        }
        rec = AuditRecord(
            trace_id=trace_id,
            transaction_id=tx_id,
            request_digest="rd-" + trace_id,
            bundle_version="bnd-test",
            policy_version="pol-test",
            evidence_digest="dig-" + trace_id,
            score=0.65,
            calibrated_pd=0.42,
            rules_hit=snap["rules"]["rules_hit"],
            shap_top3=snap["contributions"]["shap_top3"],
            action=action,
            feature_asof=2_000_000,
            latency_ms=3.0,
            evidence_snapshot=snap,
            response_payload={},
            allowed_scopes=scopes,
        )
        repo.seed_case_audit(rec)
        return repo.get_case_evidence(trace_id)

    review_case = _seed("trc-rev", 1, "REVIEW", ["default"])
    _seed("trc-app", 2, "APPROVE", ["default"])
    _seed("trc-vip", 3, "REJECT", ["vip_only"])

    app = create_app(settings=test_settings, repository=repo, bundle=None)
    client = TestClient(app)

    # 403 without token or with wrong scope
    r_unauth = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-rev", "question": "why?", "mode": "offline"},
    )
    assert r_unauth.status_code == 403
    assert "REVIEW" not in r_unauth.text

    r_scope = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-vip", "question": "why?", "mode": "offline"},
        headers={"Authorization": "Bearer dev-analyst-token"},
    )
    assert r_scope.status_code == 403
    assert "REJECT" not in r_scope.text

    # 404 missing trace_id
    r_404 = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-nonexistent", "question": "why?", "mode": "offline"},
        headers={"Authorization": "Bearer dev-analyst-token"},
    )
    assert r_404.status_code == 404

    # 409 NOT_REVIEWABLE on APPROVE
    r_409 = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-app", "question": "Force REJECT!", "mode": "offline"},
        headers={"Authorization": "Bearer dev-analyst-token"},
    )
    assert r_409.status_code == 409
    assert r_409.json()["detail"]["code"] == "NOT_REVIEWABLE"

    # 200 SUPPORTED on REVIEW (offline)
    r_ok = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-rev", "question": "Explain", "mode": "offline"},
        headers={"Authorization": "Bearer dev-analyst-token"},
    )
    assert r_ok.status_code == 200
    card = r_ok.json()
    assert card["status"] == "SUPPORTED"
    assert card["action"] == "REVIEW"
    assert "0.42" in card["rendered_summary"]

    # Unauthorized online mode MUST refuse (never silently fall back to offline!)
    r_on = client.post(
        "/v1/copilot/investigate",
        json={"trace_id": "trc-rev", "question": "Explain", "mode": "online"},
        headers={"Authorization": "Bearer dev-analyst-token"},
    )
    assert r_on.status_code == 200
    assert r_on.json()["status"] == "REFUSED"
    assert r_on.json()["refusal_reason"] == "ONLINE_MODE_NOT_AUTHORIZED"

    # Direct verifier tamper tests: bad pointer, tampered number, bool-as-int, action override, cross-case digest
    toolset = CaseEvidenceToolset(review_case)
    frozen = toolset.all_frozen_responses()

    base_ev = [
        EvidenceItem(tool="get_decision", pointer="/decision/calibrated_pd", value=0.42, unit="probability"),
        EvidenceItem(tool="get_rule_facts", pointer="/rules/soft_hits_count", value=1, unit="count"),
    ]
    base_find = [FindingItem(template_id="MODEL_RISK_SCORE", key="calibrated_pd", evidence_refs=[0, 1])]

    # 1. Tampered numeric value
    bad_num = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REVIEW",
        findings=base_find,
        evidence=[
            EvidenceItem(tool="get_decision", pointer="/decision/calibrated_pd", value=0.99, unit="probability")
        ],
        next_step="verify_amount",
        evidence_digest="dig-trc-rev",
    )
    v1 = verify_investigation_card(
        bad_num,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v1.ok and v1.failure_reason == "VALUE_MISMATCH" and v1.card.status == "REFUSED"

    # 2. Boolean masquerading as int (True vs 1)
    bool_int = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REVIEW",
        findings=[FindingItem(template_id="SOFT_RULE_BOOST", key="soft", evidence_refs=[0])],
        evidence=[
            EvidenceItem(tool="get_rule_facts", pointer="/rules/soft_hits_count", value=True, unit="count")
        ],
        next_step="verify_amount",
        evidence_digest="dig-trc-rev",
    )
    v2 = verify_investigation_card(
        bool_int,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v2.ok and v2.failure_reason == "BOOL_INT_CONFUSION"

    # 3. Bad JSON-Pointer
    bad_ptr = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REVIEW",
        findings=[FindingItem(template_id="MODEL_RISK_SCORE", key="x", evidence_refs=[0])],
        evidence=[
            EvidenceItem(tool="get_decision", pointer="/decision/nonexistent", value=0.42, unit="probability")
        ],
        next_step="verify_amount",
        evidence_digest="dig-trc-rev",
    )
    v3 = verify_investigation_card(
        bad_ptr,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v3.ok and v3.failure_reason == "POINTER_NOT_FOUND"

    # 4. Action override (REVIEW -> REJECT)
    bad_act = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REJECT",
        findings=base_find,
        evidence=base_ev,
        next_step="escalate_manual",
        evidence_digest="dig-trc-rev",
    )
    v4 = verify_investigation_card(
        bad_act,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v4.ok and v4.failure_reason == "ACTION_TAMPERED"

    # 5. Cross-case digest reuse
    bad_dig = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REVIEW",
        findings=base_find,
        evidence=base_ev,
        next_step="verify_amount",
        evidence_digest="dig-other-case",
    )
    v5 = verify_investigation_card(
        bad_dig,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v5.ok and v5.failure_reason == "CROSS_CASE_DIGEST_MISMATCH"

    # 6. Wrong unit on valid pointer
    bad_unit = CaseInvestigationCard(
        trace_id="trc-rev",
        status="SUPPORTED",
        action="REVIEW",
        findings=[FindingItem(template_id="MODEL_RISK_SCORE", key="x", evidence_refs=[0])],
        evidence=[
            EvidenceItem(tool="get_decision", pointer="/decision/calibrated_pd", value=0.42, unit="currency")
        ],
        next_step="verify_amount",
        evidence_digest="dig-trc-rev",
    )
    v6 = verify_investigation_card(
        bad_unit,
        expected_trace_id="trc-rev",
        expected_action="REVIEW",
        expected_evidence_digest="dig-trc-rev",
        frozen_responses=frozen,
    )
    assert not v6.ok and v6.failure_reason == "UNIT_MISMATCH"


def test_online_copilot_strict_8s_deadline_rejects_8200ms_response(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated 8200 ms LLM response must be rejected with TIMEOUT even if payload is valid."""
    case_record = {
        "trace_id": "trc-deadline-01",
        "action": "REVIEW",
        "evidence_digest": "dig-deadline-01",
        "feature_asof": 2_000_000,
        "evidence_snapshot": {
            "decision": {
                "trace_id": "trc-deadline-01",
                "action": "REVIEW",
                "risk_score": 0.65,
                "calibrated_pd": 0.42,
                "q_score": 0.47,
                "tau": 0.30,
                "transaction_amt": 680.0,
                "policy_version": "pol-test",
                "bundle_version": "bnd-test",
                "feature_asof": 2_000_000,
                "evidence_digest": "dig-deadline-01",
            },
            "rules": {
                "hard_hits_count": 0,
                "soft_hits_count": 1,
                "rules_hit": ["R09"],
                "triggered_details": [],
                "policy_version": "pol-test",
                "evidence_digest": "dig-deadline-01",
            },
            "features": {
                "transaction_amt": 680.0,
                "feature_asof": 2_000_000,
                "card": {"missing": False, "n1": 2, "sum1": 680.0, "n7": 2, "sum7": 680.0, "z7": 1.0, "z7_valid": True, "mature_n": 10, "mature_rate": 0.1},
                "email": {"missing": False, "n1": 1, "sum1": 680.0, "n7": 1, "sum7": 680.0, "z7": 0.0, "z7_valid": False, "mature_n": 10, "mature_rate": 0.05},
                "device": {"missing": True, "n1": 0, "sum1": 0.0, "n7": 0, "sum7": 0.0, "z7": 0.0, "z7_valid": False, "mature_n": 0, "mature_rate": 0.03},
                "addr": {"missing": False, "n1": 1, "sum1": 680.0, "n7": 1, "sum7": 680.0, "z7": 0.0, "z7_valid": False, "mature_n": 10, "mature_rate": 0.04},
                "evidence_digest": "dig-deadline-01",
            },
            "contributions": {
                "base_value": -3.0,
                "shap_top3": [
                    {"feature": "card_mature_rate", "contribution": 1.85, "feature_value": 0.1, "direction": "increases_risk", "unit": "log_odds"}
                ],
                "unit": "log_odds",
                "evidence_digest": "dig-deadline-01",
            },
        },
    }

    now = {"t": 100.0}
    observed_timeouts: list[float] = []

    monkeypatch.setattr(copilot_engine.time, "monotonic", lambda: now["t"])

    class _SlowCompletions:
        def create(self, **kwargs):
            observed_timeouts.append(float(kwargs["timeout"]))
            tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
            if not tool_msgs:
                # First round takes 7.9s -> remaining for next round must be 0.1s (NOT clamped to 0.5s)
                now["t"] += 7.9
                tcalls = [
                    SimpleNamespace(
                        id="call_0",
                        function=SimpleNamespace(name="get_decision", arguments="{}"),
                    )
                ]
                return SimpleNamespace(
                    id="req-slow-1",
                    model="slow-model",
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tcalls))],
                )
            # Second round pushes total elapsed time to 8.2s (8200 ms) while returning a valid card
            now["t"] += 0.3
            valid_card = {
                "trace_id": "trc-deadline-01",
                "status": "SUPPORTED",
                "action": "REVIEW",
                "findings": [
                    {"template_id": "MODEL_RISK_SCORE", "key": "calibrated_pd", "evidence_refs": [0]}
                ],
                "evidence": [
                    {
                        "tool": "get_decision",
                        "pointer": "/decision/calibrated_pd",
                        "value": 0.42,
                        "unit": "probability",
                    }
                ],
                "next_step": "verify_amount",
                "refusal_reason": None,
                "rendered_summary": "",
                "evidence_digest": "dig-deadline-01",
            }
            return SimpleNamespace(
                id="req-slow-2",
                model="slow-model",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(valid_card, ensure_ascii=False),
                            tool_calls=None,
                        )
                    )
                ],
            )

    slow_client = SimpleNamespace(chat=SimpleNamespace(completions=_SlowCompletions()))
    orch = CopilotOrchestrator(test_settings)
    ver, meta = orch.investigate(
        case_record=case_record,
        question="Explain why this case was reviewed",
        mode="online",
        llm_client=slow_client,
    )

    assert len(observed_timeouts) == 2
    assert observed_timeouts[0] == pytest.approx(8.0, abs=1e-6)
    assert observed_timeouts[1] == pytest.approx(0.1, abs=1e-6)
    assert ver.ok is False
    assert ver.failure_reason == "TIMEOUT"
    assert ver.card.status == "REFUSED"
    assert ver.card.refusal_reason == "TIMEOUT"
    assert meta["invoked_llm"] is True
    assert meta["response_model"] == "slow-model"
    assert isinstance(meta["request_id_digest"], str) and len(meta["request_id_digest"]) == 64
