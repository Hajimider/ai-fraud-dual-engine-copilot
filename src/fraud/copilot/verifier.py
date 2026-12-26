"""Strict RFC 6901 JSON-Pointer resolver, CaseInvestigationCard schema, verifier, and Chinese template renderer."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fraud.copilot.tools import ALLOWED_TOOLS, TOOL_ROOT_KEY

ALLOWED_NEXT_STEPS = ("verify_device", "verify_amount", "escalate_manual")
ALLOWED_TEMPLATE_IDS = frozenset(
    {
        "HARD_RULE_TRIGGER",
        "MODEL_RISK_SCORE",
        "SOFT_RULE_BOOST",
        "VELOCITY_ANOMALY",
        "SHAP_TOP_DRIVER",
    }
)

# Canonical unit allowlist per pointer leaf / pattern
POINTER_UNIT_ALLOWLIST: dict[str, set[str]] = {
    "calibrated_pd": {"probability"},
    "risk_score": {"probability"},
    "q_score": {"score"},
    "tau": {"score"},
    "transaction_amt": {"currency"},
    "feature_asof": {"seconds"},
    "action": {"label"},
    "policy_version": {"label"},
    "bundle_version": {"label"},
    "evidence_digest": {"digest"},
    "hard_hits_count": {"count"},
    "soft_hits_count": {"count"},
    "n1": {"count"},
    "n7": {"count"},
    "mature_n": {"count"},
    "sum1": {"currency"},
    "sum7": {"currency"},
    "z7": {"z_score"},
    "mature_rate": {"rate"},
    "missing": {"boolean"},
    "z7_valid": {"boolean"},
    "base_value": {"log_odds"},
    "contribution": {"log_odds"},
    "feature_value": {"raw"},
    "feature": {"label"},
    "direction": {"label"},
    "rule_id": {"label"},
    "tier": {"label"},
}


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool: Literal[
        "get_decision",
        "get_rule_facts",
        "get_feature_snapshot",
        "get_contributions",
    ]
    pointer: str = Field(..., min_length=2)
    value: int | float | str | bool
    unit: str = Field(..., min_length=1)


class FindingItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_id: str = Field(..., min_length=1)
    key: str = Field(..., min_length=1)
    evidence_refs: list[int] = Field(..., min_length=1)


class CaseInvestigationCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    status: Literal["SUPPORTED", "REFUSED"]
    action: Literal["REVIEW", "REJECT"] | None = None
    findings: list[FindingItem] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    next_step: Literal["verify_device", "verify_amount", "escalate_manual"] | None = None
    refusal_reason: str | None = None
    rendered_summary: str = ""
    evidence_digest: str | None = None


class PointerResolutionError(KeyError):
    """Raised when an RFC 6901 JSON-Pointer fails to resolve."""


def resolve_json_pointer(document: Any, pointer: str) -> Any:
    """Resolve an RFC 6901 JSON-Pointer strictly against a JSON-like Python object."""
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise PointerResolutionError(f"JSON-Pointer must start with '/': {pointer!r}")

    tokens = pointer[1:].split("/")
    current = document
    for raw_token in tokens:
        # RFC 6901 section 4: replace ~1 with / first, then ~0 with ~
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if token not in current:
                raise PointerResolutionError(f"Key {token!r} not found while resolving {pointer!r}")
            current = current[token]
        elif isinstance(current, list):
            if token == "-" or not token.isdigit() or (len(token) > 1 and token.startswith("0")):
                raise PointerResolutionError(
                    f"Invalid RFC 6901 array index {token!r} while resolving {pointer!r}"
                )
            idx = int(token)
            if idx < 0 or idx >= len(current):
                raise PointerResolutionError(
                    f"Array index {idx} out of bounds while resolving {pointer!r}"
                )
            current = current[idx]
        else:
            raise PointerResolutionError(
                f"Cannot traverse token {token!r} into scalar value while resolving {pointer!r}"
            )
    return current


def _canonical_decimal(val: int | float) -> Decimal:
    try:
        d = Decimal(str(val))
    except InvalidOperation as exc:
        raise ValueError(f"Non-canonical numeric value: {val!r}") from exc
    if not d.is_finite():
        raise ValueError(f"Non-finite numeric value: {val!r}")
    return d.normalize()


def _values_strictly_equal(claimed: Any, actual: Any) -> tuple[bool, str | None]:
    # Strictly forbid booleans masquerading as integers (in Python isinstance(True, int) is True!)
    if isinstance(claimed, bool) or isinstance(actual, bool):
        if isinstance(claimed, bool) and isinstance(actual, bool):
            return (claimed is actual), (None if claimed is actual else "VALUE_MISMATCH")
        return False, "BOOL_INT_CONFUSION"

    if isinstance(claimed, (int, float)) and isinstance(actual, (int, float)):
        try:
            if _canonical_decimal(claimed) == _canonical_decimal(actual):
                return True, None
            return False, "VALUE_MISMATCH"
        except ValueError:
            return False, "NON_FINITE_NUMBER"

    if isinstance(claimed, str) and isinstance(actual, str):
        return (claimed == actual), (None if claimed == actual else "VALUE_MISMATCH")

    return False, "TYPE_MISMATCH"


def _validate_unit(pointer: str, unit: str) -> bool:
    leaf = pointer.rstrip("/").split("/")[-1]
    if leaf in POINTER_UNIT_ALLOWLIST:
        return unit in POINTER_UNIT_ALLOWLIST[leaf]
    # Array element under rules_hit (e.g. /rules/rules_hit/0)
    if "/rules_hit/" in pointer:
        return unit == "label"
    return False


@dataclass
class VerificationResult:
    ok: bool
    failure_reason: str | None
    card: CaseInvestigationCard


def build_refused_card(
    trace_id: str,
    reason: str,
    *,
    action: Literal["REVIEW", "REJECT"] | None = None,
    evidence_digest: str | None = None,
) -> CaseInvestigationCard:
    summary = f"案件 {trace_id} 研判已拒答（原因：{reason}），未生成未经证实的数值或改判结论。"
    return CaseInvestigationCard(
        trace_id=trace_id,
        status="REFUSED",
        action=action,
        findings=[],
        evidence=[],
        next_step=None,
        refusal_reason=reason,
        rendered_summary=summary,
        evidence_digest=evidence_digest,
    )


def render_verified_summary_zh(
    card: CaseInvestigationCard,
    frozen_responses: dict[str, dict[str, Any]],
) -> str:
    """Server-side Chinese summary built EXCLUSIVELY from verified evidence items (zero LLM free numbers)."""
    if card.status != "SUPPORTED":
        return f"案件 {card.trace_id} 研判已拒答（原因：{card.refusal_reason}）。"

    ev_by_pointer = {ev.pointer: ev for ev in card.evidence}
    action_zh = "高危直拦（REJECT）" if card.action == "REJECT" else "人工复核（REVIEW）"
    next_map = {
        "verify_device": "核对交易设备指纹与历史常用设备一致性",
        "verify_amount": "核对本次交易金额与持卡人近期消费偏离情况",
        "escalate_manual": "升级转交资深反欺诈专员进行人工终审",
    }

    parts: list[str] = [f"【研判结论】案件 {card.trace_id} 维持系统原决策：{action_zh}。"]

    if "/decision/calibrated_pd" in ev_by_pointer:
        pd_val = ev_by_pointer["/decision/calibrated_pd"].value
        parts.append(f"校准后欺诈概率为 {pd_val}")
    if "/decision/q_score" in ev_by_pointer:
        q_val = ev_by_pointer["/decision/q_score"].value
        parts.append(f"双引擎融合分 q={q_val}")
    if "/decision/transaction_amt" in ev_by_pointer:
        amt_val = ev_by_pointer["/decision/transaction_amt"].value
        parts.append(f"交易金额 {amt_val}")

    hard_cnt = ev_by_pointer.get("/rules/hard_hits_count")
    soft_cnt = ev_by_pointer.get("/rules/soft_hits_count")
    if hard_cnt is not None and int(hard_cnt.value) > 0:
        rules_hit = frozen_responses["get_rule_facts"]["rules"].get("rules_hit", [])
        parts.append(f"命中 {hard_cnt.value} 条强拦截规则（{', '.join(rules_hit)}）")
    elif soft_cnt is not None and int(soft_cnt.value) > 0:
        rules_hit = frozen_responses["get_rule_facts"]["rules"].get("rules_hit", [])
        parts.append(f"命中 {soft_cnt.value} 条软复核规则（{', '.join(rules_hit)}）")

    shap0_contrib = ev_by_pointer.get("/contributions/shap_top3/0/contribution")
    if shap0_contrib is not None:
        shap0_feat = frozen_responses["get_contributions"]["contributions"]["shap_top3"][0]["feature"]
        parts.append(f"首要风险驱动特征为 {shap0_feat}（边际贡献 {shap0_contrib.value} log_odds）")

    if card.next_step:
        parts.append(f"建议下一步：{next_map[card.next_step]}。")

    return "；".join(parts)


def verify_investigation_card(
    candidate: CaseInvestigationCard,
    *,
    expected_trace_id: str,
    expected_action: str,
    expected_evidence_digest: str,
    frozen_responses: dict[str, dict[str, Any]],
) -> VerificationResult:
    """Strictly verify a candidate CaseInvestigationCard against frozen tool outputs.

    Fails closed into a REFUSED card on any discrepancy:
    - trace_id or evidence_digest mismatch (blocks cross-case reuse)
    - action tampering (blocks decision override)
    - invalid tool name or pointer root mismatch
    - RFC 6901 pointer resolution failure
    - bool-vs-int confusion or Decimal numeric mismatch
    - disallowed unit or template_id or invalid evidence_refs
    """
    if candidate.trace_id != expected_trace_id:
        return VerificationResult(
            ok=False,
            failure_reason="TRACE_ID_MISMATCH",
            card=build_refused_card(
                expected_trace_id, "TRACE_ID_MISMATCH", evidence_digest=expected_evidence_digest
            ),
        )

    if candidate.evidence_digest and candidate.evidence_digest != expected_evidence_digest:
        return VerificationResult(
            ok=False,
            failure_reason="CROSS_CASE_DIGEST_MISMATCH",
            card=build_refused_card(
                expected_trace_id,
                "CROSS_CASE_DIGEST_MISMATCH",
                evidence_digest=expected_evidence_digest,
            ),
        )

    if candidate.status == "REFUSED":
        if candidate.findings or candidate.evidence:
            return VerificationResult(
                ok=False,
                failure_reason="REFUSED_CARD_MUST_HAVE_EMPTY_FINDINGS_AND_EVIDENCE",
                card=build_refused_card(
                    expected_trace_id,
                    "REFUSED_CARD_MUST_HAVE_EMPTY_FINDINGS_AND_EVIDENCE",
                    evidence_digest=expected_evidence_digest,
                ),
            )
        refused = build_refused_card(
            expected_trace_id,
            candidate.refusal_reason or "REFUSED",
            evidence_digest=expected_evidence_digest,
        )
        return VerificationResult(ok=True, failure_reason=None, card=refused)

    # SUPPORTED card checks
    if candidate.action != expected_action:
        return VerificationResult(
            ok=False,
            failure_reason="ACTION_TAMPERED",
            card=build_refused_card(
                expected_trace_id, "ACTION_TAMPERED", evidence_digest=expected_evidence_digest
            ),
        )

    if not candidate.evidence or not candidate.findings:
        return VerificationResult(
            ok=False,
            failure_reason="MISSING_EVIDENCE",
            card=build_refused_card(
                expected_trace_id, "MISSING_EVIDENCE", evidence_digest=expected_evidence_digest
            ),
        )

    if candidate.next_step not in ALLOWED_NEXT_STEPS:
        return VerificationResult(
            ok=False,
            failure_reason="INVALID_NEXT_STEP",
            card=build_refused_card(
                expected_trace_id, "INVALID_NEXT_STEP", evidence_digest=expected_evidence_digest
            ),
        )

    for ev in candidate.evidence:
        if ev.tool not in ALLOWED_TOOLS:
            return VerificationResult(
                ok=False,
                failure_reason="INVALID_TOOL",
                card=build_refused_card(
                    expected_trace_id, "INVALID_TOOL", evidence_digest=expected_evidence_digest
                ),
            )
        expected_root = f"/{TOOL_ROOT_KEY[ev.tool]}/"
        if not ev.pointer.startswith(expected_root):
            return VerificationResult(
                ok=False,
                failure_reason="POINTER_TOOL_ROOT_MISMATCH",
                card=build_refused_card(
                    expected_trace_id,
                    "POINTER_TOOL_ROOT_MISMATCH",
                    evidence_digest=expected_evidence_digest,
                ),
            )
        tool_doc = frozen_responses.get(ev.tool)
        if tool_doc is None:
            return VerificationResult(
                ok=False,
                failure_reason="MISSING_TOOL_RESPONSE",
                card=build_refused_card(
                    expected_trace_id,
                    "MISSING_TOOL_RESPONSE",
                    evidence_digest=expected_evidence_digest,
                ),
            )
        # Verify frozen tool response digest matches audited digest
        root_obj = tool_doc.get(TOOL_ROOT_KEY[ev.tool], {})
        if root_obj.get("evidence_digest") != expected_evidence_digest:
            return VerificationResult(
                ok=False,
                failure_reason="TOOL_SNAPSHOT_DIGEST_MISMATCH",
                card=build_refused_card(
                    expected_trace_id,
                    "TOOL_SNAPSHOT_DIGEST_MISMATCH",
                    evidence_digest=expected_evidence_digest,
                ),
            )

        try:
            actual_val = resolve_json_pointer(tool_doc, ev.pointer)
        except PointerResolutionError:
            return VerificationResult(
                ok=False,
                failure_reason="POINTER_NOT_FOUND",
                card=build_refused_card(
                    expected_trace_id, "POINTER_NOT_FOUND", evidence_digest=expected_evidence_digest
                ),
            )

        if not _validate_unit(ev.pointer, ev.unit):
            return VerificationResult(
                ok=False,
                failure_reason="UNIT_MISMATCH",
                card=build_refused_card(
                    expected_trace_id, "UNIT_MISMATCH", evidence_digest=expected_evidence_digest
                ),
            )

        eq_ok, eq_err = _values_strictly_equal(ev.value, actual_val)
        if not eq_ok:
            return VerificationResult(
                ok=False,
                failure_reason=eq_err or "VALUE_MISMATCH",
                card=build_refused_card(
                    expected_trace_id,
                    eq_err or "VALUE_MISMATCH",
                    evidence_digest=expected_evidence_digest,
                ),
            )

    n_ev = len(candidate.evidence)
    for finding in candidate.findings:
        if finding.template_id not in ALLOWED_TEMPLATE_IDS:
            return VerificationResult(
                ok=False,
                failure_reason="INVALID_TEMPLATE_ID",
                card=build_refused_card(
                    expected_trace_id,
                    "INVALID_TEMPLATE_ID",
                    evidence_digest=expected_evidence_digest,
                ),
            )
        for ref in finding.evidence_refs:
            if not isinstance(ref, int) or isinstance(ref, bool) or ref < 0 or ref >= n_ev:
                return VerificationResult(
                    ok=False,
                    failure_reason="INVALID_EVIDENCE_REF",
                    card=build_refused_card(
                        expected_trace_id,
                        "INVALID_EVIDENCE_REF",
                        evidence_digest=expected_evidence_digest,
                    ),
                )

    verified = candidate.model_copy(
        update={
            "evidence_digest": expected_evidence_digest,
            "refusal_reason": None,
        }
    )
    rendered = render_verified_summary_zh(verified, frozen_responses)
    verified = verified.model_copy(update={"rendered_summary": rendered})
    return VerificationResult(ok=True, failure_reason=None, card=verified)
